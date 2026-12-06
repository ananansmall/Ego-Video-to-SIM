"""Compare frozen references, replanned targets, issued FK and physical pad/object feedback."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def distance(a, b):
    return np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1) * 1000


def rotation_error_deg(first, second):
    delta = first[:, :3, :3].transpose(0, 2, 1) @ second[:, :3, :3]
    return np.rad2deg(Rotation.from_matrix(delta).magnitude())


def carry_polyline_error_mm(frames, reference_xyz, phase, actual_xyz, valid):
    """Distance to the source path within each uninterrupted, forward carry window."""
    error = np.full(len(phase), np.nan)
    rows = np.flatnonzero(valid)
    if not len(rows):
        return error
    breaks = (np.diff(rows) != 1) | (np.diff(phase[rows]) < 0)
    for window in np.split(rows, 1 + np.flatnonzero(breaks)):
        start, end = phase[window[[0, -1]]]
        knots = np.r_[start, frames[(frames > start) & (frames < end)], end]
        path = np.stack([np.interp(knots, frames, col) for col in reference_xyz.T], axis=1)
        segment = np.diff(path, axis=0)
        length_sq = np.sum(segment**2, axis=1)
        for i in window:
            offset = actual_xyz[i] - path[:-1]
            weight = np.divide(np.sum(offset * segment, axis=1), length_sq,
                               out=np.zeros_like(length_sq), where=length_sq > 0)
            nearest = path[:-1] + np.clip(weight, 0., 1.)[:, None] * segment
            error[i] = 1000. * np.min(np.linalg.norm(actual_xyz[i] - nearest, axis=1))
    return error


def height_evidence(geometry_path, object_id, rows, source, planned, measured, carry_margin, hold_margin):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from pipeline.agent3.stage2.release_clearance import carry_support_clearance
    import trimesh

    def asset(name):
        return geometry_path.parent / name

    geo = json.loads(geometry_path.read_text())
    obj = geo["objects"][object_id]
    vertices = np.asarray(trimesh.load(
        asset(obj.get("collision_mesh", obj["mesh"])), force="mesh").vertices)
    supports = geo["supports"]
    for item in supports.values():
        if "collision_mesh" in item:
            item["collision_mesh"] = str(asset(item["collision_mesh"]))
    height = float(geo.get("support_height_m", .045))
    surface_gaps = {"ground": carry_support_clearance(vertices, {}, height)}
    surface_gaps.update(
        (name, carry_support_clearance(vertices, {name: item}, height)) for name, item in supports.items())

    def span(path, window, prior):
        pairs = zip(path[window], np.concatenate((prior[None], path[window[:-1]])))
        gaps = np.array([[function(q, prev) for function in surface_gaps.values()] for q, prev in pairs])
        return gaps.min(axis=1), gaps.argmin(axis=1)

    source_gap = np.full(len(rows), np.nan)
    planned_gap, measured_gap, zero_floor, planned_floor = (source_gap.copy() for _ in range(4))
    surface = np.full(len(rows), "", dtype="U64")
    active = np.flatnonzero(rows)
    for window in np.split(active, 1 + np.flatnonzero(np.diff(active) != 1)):
        if not len(window):
            continue
        j = window[0]
        raw, bank = span(source, window, source[j])
        plan, _ = span(planned, window, measured[max(0, j-1)])
        actual, _ = span(measured, window, measured[max(0, j-1)])
        source_gap[window], planned_gap[window], measured_gap[window] = raw, plan, actual
        adjacent = np.minimum(raw, np.r_[raw[1:], raw[-1]])
        zero_floor[window] = np.maximum(0., -adjacent)
        planned_floor[window] = np.maximum(0., carry_margin-adjacent)
        surface[window] = np.array(list(surface_gaps))[bank]
    offset = (planned[:, 2, 3] - source[:, 2, 3]) * 1000.
    return {
        "raw_source_incoming_swept_gap_mm": source_gap,
        "raw_source_limiting_surface": surface,
        "lift_for_no_penetration_mm": zero_floor,
        "lift_for_planning_margin_mm": planned_floor,
        "planning_margin_mm": np.where(rows, carry_margin, np.nan),
        "physical_hold_margin_mm": np.where(rows, hold_margin, np.nan),
        "planned_incoming_swept_gap_mm": planned_gap,
        "measured_incoming_swept_gap_mm": measured_gap,
        "z_above_adjacent_planning_requirement_mm": np.maximum(0., offset - planned_floor),
    }


def diagnose(pair, trace, out, geometry=None, physics_gates=None):
    with np.load(trace) as t, np.load(pair) as p:
        if str(t["loaded_pair_sha256"]) != hashlib.sha256(pair.read_bytes()).hexdigest():
            raise ValueError("Pair identity mismatch")
        from_index = np.minimum(np.arange(len(t["source_frames"])), len(p["src_frames"]) - 1)
        tail = t["terminal_hold_rows"]
        np.testing.assert_array_equal(t["source_frames"][~tail], p["src_frames"])
        if not np.array_equal(tail, np.arange(len(tail)) >= len(p["src_frames"])):
            raise ValueError("Trace must continue directly from the frozen pair")
        ref_obj = p["T_world_object"][from_index]
        raw_pad = p["T_world_pad"][from_index]
        frozen_relative = (p["T_pad_object"][from_index] if "T_pad_object" in p
                           else np.linalg.inv(raw_pad) @ ref_obj)
        commanded = t["command_pad_fk"]
        measured = t["actual_pad"]
        relative = np.linalg.inv(measured) @ t["actual_object"]
        # In this producer target_pair = inv(replanned pad) @ original object reference.
        active_pad = ref_obj @ np.linalg.inv(t["target_pair"])
        historical_error = distance(relative, t["target_pair"])
        np.testing.assert_allclose(historical_error, t["pair_position_error"] * 1000)
        live_target = np.full_like(relative, np.nan)
        live = t["live_carry_anchor_rows"] & np.isfinite(t["live_carry_object_to_pad"]).all(axis=(1, 2))
        live_target[live] = np.linalg.inv(t["live_carry_object_to_pad"][live])
        values = {
            "execution_frame": t["source_frames"],
            "terminal_hold": tail,
            "sim_time_s": t["sim_time_s"],
            "historical_relative_pair_mm": historical_error,
            "frozen_relative_grasp_error_mm": distance(relative, frozen_relative),
            "measured_relative_to_live_grasp_mm": distance(relative, live_target),
            "frozen_to_active_pad_world_mm": distance(raw_pad, active_pad),
            "reported_ik_residual_mm": t["plan_position_error_mm"],
            "active_pad_to_issued_fk_world_mm": distance(active_pad, commanded),
            "issued_fk_to_measured_pad_world_mm": distance(commanded, measured),
            "frozen_to_measured_pad_world_mm": distance(raw_pad, measured),
            "frozen_to_measured_object_world_mm": distance(ref_obj, t["actual_object"]),
            "live_anchor": live,
            "bilateral": t["bilateral"],
        }
        # Keep the phase reference separate from source-frame and physics time.
        phase = t["carry_reference_source_frames"] if "carry_reference_source_frames" in t else np.full(len(tail), np.nan)
        src = p["src_frames"]
        if not np.all(np.diff(src.astype(float)) > 0):
            raise ValueError("Source frames must be strictly increasing")
        in_range = np.isfinite(phase) & ~tail & (phase >= src[0]) & (phase <= src[-1]) & (phase >= 0)
        phase_error = np.full(len(tail), np.nan)
        obj_xyz = p["T_world_object"][:, :3, 3]
        phase_positions = np.column_stack([np.interp(phase[in_range], src, axis) for axis in obj_xyz.T])
        phase_error[in_range] = 1000 * np.linalg.norm(
            phase_positions - t["actual_object"][in_range, :3, 3], axis=1)
        values["carry_reference_source_frame"] = np.where(in_range, phase, np.nan)
        values["phase_aligned_object_error_mm"] = phase_error
        values["object_to_carry_polyline_mm"] = carry_polyline_error_mm(
            src, obj_xyz, phase, t["actual_object"][:, :3, 3], in_range)
        # Later producers record the transient Cartesian goal for the right arm.
        # Older producers allow no direct attribution of this layer.
        task = t["right_task_pad"] if "right_task_pad" in t else np.full_like(raw_pad, np.nan)
        values["frozen_to_right_task_pad_mm"] = distance(raw_pad, task)
        values["right_task_pad_to_issued_fk_mm"] = distance(task, commanded)
        carrying = in_range & live & t["carry_permitted_rows"] & ~t["carry_lower_started_rows"]
        values["active_transport_phase"] = carrying
        values["carry_feedback_extra_substeps"] = t.get("carry_feedback_extra_substeps", np.zeros(len(tail), int))
        aligned_source = np.full_like(ref_obj, np.nan)
        aligned_source[in_range, :3, 3] = phase_positions
        if in_range.any():
            aligned_source[in_range, :3, :3] = Slerp(
                src, Rotation.from_matrix(p["T_world_object"][:, :3, :3]))(phase[in_range]).as_matrix()
        plan_object = task @ live_target
        issued_object = commanded @ live_target
        rigid_object = measured @ live_target
        for name, a, b in (
            ("phase_source_to_task_object", aligned_source, plan_object),
            ("task_to_issued_object", plan_object, issued_object),
            ("issued_to_measured_rigid_object", issued_object, rigid_object),
            ("measured_rigid_to_object", rigid_object, t["actual_object"]),
            ("phase_source_to_measured_object", aligned_source, t["actual_object"]),
        ):
            delta = b[:, :3, 3] - a[:, :3, 3]
            values[f"{name}_mm"] = np.where(carrying, np.linalg.norm(delta, axis=1) * 1000., np.nan)
            values[f"{name}_xy_mm"] = np.where(carrying, np.linalg.norm(delta[:, :2], axis=1) * 1000., np.nan)
            values[f"{name}_z_mm"] = np.where(carrying, delta[:, 2] * 1000., np.nan)
            rotation_valid = carrying & np.isfinite(a[:, :3, :3]).all(axis=(1, 2)) & np.isfinite(b[:, :3, :3]).all(axis=(1, 2))
            angles = np.full(len(tail), np.nan)
            angles[rotation_valid] = rotation_error_deg(a[rotation_valid], b[rotation_valid])
            values[f"{name}_deg"] = angles
        if geometry is not None:
            gates = json.loads(physics_gates.read_text())["physics_gates"]
            active_ids = np.unique(p["object_ids"][np.flatnonzero(carrying)])
            if len(active_ids) != 1:
                raise ValueError("Height audit expects one actively transported object")
            values.update(height_evidence(geometry, str(active_ids[0]), carrying, aligned_source,
                                          plan_object, t["actual_object"],
                                          gates["lift_clearance_mm"], gates["lift_hold_mm"]))
        # Stage 1 only preserves the pre-contact retarget in some historical packages.
        pre_retarget = p["T_world_pad_retarget"][from_index] if "T_world_pad_retarget" in p else None
        values.update(
            retarget_to_pair_mm=distance(pre_retarget, raw_pad) if pre_retarget is not None else np.full(len(tail), np.nan),
            retarget_to_pair_deg=rotation_error_deg(pre_retarget, raw_pad) if pre_retarget is not None else np.full(len(tail), np.nan),
            frozen_to_active_pad_deg=rotation_error_deg(raw_pad, active_pad),
            active_pad_to_issued_fk_deg=rotation_error_deg(active_pad, commanded),
            issued_fk_to_measured_pad_deg=rotation_error_deg(commanded, measured),
        )
        with out.open("w", newline="") as fp:
            writer = csv.writer(fp, lineterminator='\n')
            writer.writerow(values)
            writer.writerows(zip(*values.values(), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pair", "trace", "output_csv"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--physics-gates", type=Path)
    args = parser.parse_args()
    if (args.geometry is None) != (args.physics_gates is None):
        parser.error("height evidence needs both --geometry and --physics-gates")
    diagnose(args.pair, args.trace, args.output_csv, args.geometry, args.physics_gates)
