"""Audit ordered cup-route waypoints and distinguish IK error from execution tracking."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agent3/stage2"))
from unified_trajectory_report import pair_pose_errors


def summarize(position, angles):
    valid = np.isfinite(position) & np.isfinite(angles)
    if not np.all(valid):
        raise ValueError("pose report expects finite errors on all control rows")
    return {
        "rows": int(len(position)),
        "within_10mm_and_5deg": int(np.count_nonzero((position <= 10) & (angles <= 5))),
        "position_p95_mm": float(np.percentile(position, 95)),
        "orientation_p95_deg": float(np.percentile(angles, 95)),
        "position_max_mm": float(np.max(position)),
        "orientation_max_deg": float(np.max(angles)),
    }


def audit(case):
    pair_path = case / "package/paired_targets.npz"
    with np.load(pair_path, allow_pickle=False) as pair, np.load(
            case / "physics/multicontact_trace.npz", allow_pickle=False) as trace:
        if str(trace["loaded_pair_sha256"]) != hashlib.sha256(pair_path.read_bytes()).hexdigest():
            raise ValueError("physical trace identifies a different pair")
        planned_err = (trace["plan_position_error_mm"], trace["plan_orientation_error_deg"])
        original, command, actual = (trace[key] for key in ("source_pad", "command_pad_fk", "actual_pad"))
        stats = {
            "ik_fk_to_policy_target": summarize(*planned_err),
            "runtime_goal_to_source_pad": summarize(*pair_pose_errors(trace["right_task_pad"], original)),
            "issued_fk_to_runtime_goal": summarize(*pair_pose_errors(command, trace["right_task_pad"])),
            "issued_fk_to_source_pad": summarize(*pair_pose_errors(command, original)),
            "measured_pad_to_issued_fk": summarize(*pair_pose_errors(actual, command)),
            "measured_pad_to_source_pad": summarize(*pair_pose_errors(actual, original)),
        }
        carry = (trace["carry_reference_source_frames"] >= pair["src_frames"][0]) & trace["transport_confirmed_rows"]
        if np.any(carry):
            clock = trace["carry_reference_source_frames"][carry]
            reference = pair["T_world_pad"]
            frames = pair["src_frames"]
            retimed = np.tile(np.eye(4), (len(clock), 1, 1))
            retimed[:, :3, :3] = Slerp(frames, Rotation.from_matrix(reference[:, :3, :3]))(clock).as_matrix()
            retimed[:, :3, 3] = np.column_stack([
                np.interp(clock, frames, reference[:, axis, 3]) for axis in range(3)])
            stats["measured_carry_pad_to_retimed_source_pad"] = summarize(
                *pair_pose_errors(actual[carry], retimed))
            stats["retimed_carry_xyz_p95_mm"] = {
                name: np.percentile(1000*np.abs(pose[carry, :3, 3]-retimed[:, :3, 3]), 95, axis=0).tolist()
                for name, pose in (("runtime_goal", trace["right_task_pad"]), ("measured_pad", actual))}

        spec = case / "fixture/motion_variant.json"
        if spec.is_file():
            phases = np.interp(trace["source_time_frames"], pair["src_frames"], pair["hand_source_row"])
            stats["waypoints"] = []
            next_row = 0
            for point in json.loads(spec.read_text())["waypoints"]:
                ref = np.array(point["world_xy_m"])
                err = np.linalg.norm(trace["base_world_se2"][:, :2] - ref, axis=1)
                planned_row = int(np.argmin(abs(phases - point["source_hand_row"])))
                yaw_err = np.abs((trace["base_world_se2"][:, 2] - 1.5*np.pi + np.pi) % (2*np.pi)-np.pi)
                eligible = np.flatnonzero(
                    (np.arange(len(err)) >= next_row) & (abs(phases-point["source_hand_row"]) <= 20)
                    & trace["transport_confirmed_rows"].astype(bool))
                if not len(eligible):
                    stats["waypoints"].append({**point, "passed": False})
                    continue
                row = int(eligible[np.argmin(err[eligible])])
                next_row = row + 1
                stats["waypoints"].append({
                    **point,
                    "nearest_measured_replay_row": row,
                    "matched_replay_row": planned_row,
                    "carry_reference_frame_at_nearest_row": float(trace["carry_reference_source_frames"][row]),
                    "nearest_measured_xy_mm": float(1000*err[row]),
                    "matched_row_xy_mm": float(1000*err[planned_row]),
                    "nearest_measured_yaw_deg": float(np.rad2deg(yaw_err[row])),
                    "passed": bool(err[row] <= .020 and yaw_err[row] <= np.deg2rad(5)),
                })
        return stats


def vertical_response(baseline, variant):
    with np.load(baseline / "physics/multicontact_trace.npz") as a, np.load(
            variant / "physics/multicontact_trace.npz") as b, np.load(
            baseline / "package/paired_targets.npz") as parent, np.load(
            variant / "package/paired_targets.npz") as pair:
        clock = b["carry_reference_source_frames"]
        np.testing.assert_array_equal(parent["src_frames"], pair["src_frames"])
        selected = (clock == a["carry_reference_source_frames"]) & b["transport_confirmed_rows"]
        ground_truth_dz = 1000*(pair["T_world_pad"][:, 2, 3] - parent["T_world_pad"][:, 2, 3])
        source_rows = pair["src_frames"][ground_truth_dz != 0]
        selected &= (clock >= source_rows[0]) & (clock <= source_rows[-1])
        if np.count_nonzero(selected) < 2:
            raise ValueError("no common carry clock for the baseline and variant")
        desired_dz = np.interp(clock[selected], pair["src_frames"], ground_truth_dz)
        result = {"matched_rows": int(np.count_nonzero(selected)),
                  "reference_peak_mm": float(np.max(np.abs(desired_dz)))}
        for key in ("right_task_pad", "command_pad_fk", "actual_pad", "actual_object"):
            change = 1000*(b[key][selected, 2, 3] - a[key][selected, 2, 3])
            result[key] = {"p95_abs_mm": float(np.percentile(np.abs(change), 95)),
                           "rms_error_to_reference_mm": float(np.sqrt(np.mean((change-desired_dz)**2)))}
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "variant", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps({"baseline": audit(a.baseline), "variant": audit(a.variant),
                                 "vertical_response": vertical_response(a.baseline, a.variant)},
                                indent=2, allow_nan=False)+"\n")
