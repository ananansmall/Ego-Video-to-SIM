#!/usr/bin/env python3
"""Compare public R1 measurements with an independent same-issued-drive replay."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def _read(group, key):
    d = group[key]
    return d.asstr()[()] if d.dtype.kind in "OSU" else d[()]


def _angle_deg(a, b):
    ra = Rotation.from_matrix(np.asarray(a, dtype=np.float64)[..., :3, :3])
    rb = Rotation.from_matrix(np.asarray(b, dtype=np.float64)[..., :3, :3])
    return np.degrees((ra.inv() * rb).magnitude())


def _pose_drift(a, b):
    p = np.linalg.norm(np.asarray(a)[..., :3, 3] - np.asarray(b)[..., :3, 3], axis=-1) * 1000.
    r = _angle_deg(a, b)
    return {"max_position_mm": float(np.max(p, initial=0.)),
            "max_rotation_deg": float(np.max(r, initial=0.))}


def _frame_end_indices(source_rows, substeps, frame_steps):
    rows, subs = np.asarray(source_rows, int), np.asarray(substeps, int)
    indexes = []
    for row, count in enumerate(np.asarray(frame_steps, int)):
        found = np.flatnonzero((rows == row) & (subs == int(count) - 1))
        if len(found) != 1:
            raise ValueError(f"replay does not have exactly one terminal substep for source row {row}")
        indexes.append(int(found[0]))
    return np.asarray(indexes, dtype=int)


def _sum_by_row(values, rows, frame_count):
    values = np.asarray(values)
    out = np.zeros((frame_count,) + values.shape[1:], dtype=values.dtype)
    np.add.at(out, np.asarray(rows, int), values)
    return out


def compare(episode_hdf5, output_json, *, joint_rot_tol_rad=1e-3,
            joint_pos_tol_mm=.5, body_pos_tol_mm=.5, body_rot_tol_deg=.2):
    report = {"profile": "r1-public-issued-drive-v1",
              "episode_hdf5": str(episode_hdf5),
              "tolerances": {"joint_rotation_rad": joint_rot_tol_rad,
                             "joint_translation_mm": joint_pos_tol_mm,
                             "object_position_mm": body_pos_tol_mm,
                             "object_rotation_deg": body_rot_tol_deg}}
    with h5py.File(episode_hdf5, "r") as file:
        h = file.get("issued_drives", file)
        if h.attrs.get("profile") != "r1-public-issued-drive-v1":
            raise ValueError("episode is not an issued-drive public R1 artifact")
        source = h["source"]
        replay = h["replay/substep_measurements"]
        if "substep_measurements" in source:
            measured = source["substep_measurements"]
            source_q = _read(measured, "measured_qpos")
            source_object = _read(measured, "measured_object_pose")
            source_support = _read(measured, "support_impulse_ns")
            source_support_collision = _read(measured, "support_collision").astype(bool)
            source_self_collision = _read(measured, "self_collision").astype(bool)
            source_support_names = _read(measured, "support_names").astype(str)
            source_bilateral = None
            if "bilateral_contact" in measured:
                source_bilateral = _read(measured, "bilateral_contact").astype(bool)
            replay_indices = np.arange(len(source_q))
            measurement_resolution = "per-substep"
        else:
            measured = source["frame_measurements"]
            frame_steps = _read(measured, "physics_substeps").astype(int)
            source_q = _read(measured, "q_actual")
            source_object = _read(measured, "actual_object")
            source_support = _read(measured, "support_impulse_by_name").T
            source_support_collision = _read(measured, "support_collision_substeps").astype(int)
            source_self_collision = _read(measured, "self_collision_substeps").astype(int)
            source_bilateral = _read(measured, "bilateral_substeps").astype(int)
            source_support_names = _read(measured, "support_names").astype(str)
            replay_indices = _frame_end_indices(_read(replay, "source_row"),
                                                _read(replay, "substep_in_frame"), frame_steps)
            measurement_resolution = "frame-end (source trace predates per-substep measurements)"
        replay_q_all = _read(replay, "qpos")
        replay_object_all = _read(replay, "object_pose")
        replay_q = replay_q_all[replay_indices]
        replay_object = replay_object_all[replay_indices]
        q_delta = np.abs(np.asarray(source_q, float) - np.asarray(replay_q, float))
        if q_delta.shape != source_q.shape:
            raise ValueError("source and replay joint state shapes differ")
        joint_names = _read(h["commands"], "joint_names").astype(str)
        joint_units = ["m" if name in {"planar_joint_x", "planar_joint_y"} else "rad"
                       for name in joint_names]
        q_by_joint = {}
        q_limits_pass = True
        for j, name in enumerate(joint_names):
            max_delta = float(q_delta[:, j].max(initial=0.))
            unit = joint_units[j]
            limit = joint_pos_tol_mm / 1000. if unit == "m" else joint_rot_tol_rad
            q_limits_pass &= max_delta <= limit
            q_by_joint[name] = {"max_abs_delta": max_delta, "unit": unit, "tolerance": limit}
        object_drift = _pose_drift(source_object, replay_object)
        source_rows = _read(replay, "source_row").astype(int)
        replay_support_all = _read(replay, "support_impulse_ns")
        replay_support_names = _read(replay, "support_names").astype(str)
        if not np.array_equal(source_support_names, replay_support_names):
            raise ValueError("source and replay support name order differs")
        if measurement_resolution == "per-substep":
            replay_support = replay_support_all
            support_delta = np.abs(np.asarray(source_support, float) - np.asarray(replay_support, float))
            support_source_collision = source_support_collision
            support_replay_collision = _read(replay, "support_collision").astype(bool)
            self_replay_collision = _read(replay, "self_collision").astype(bool)
            if source_bilateral is not None:
                bilateral_source = source_bilateral
                bilateral_replay = _read(replay, "bilateral_contact").astype(bool)
            else:
                bilateral_source = bilateral_replay = None
        else:
            frame_count = len(source_support)
            summed_support = _sum_by_row(replay_support_all, source_rows, frame_count)
            support_delta = np.abs(np.asarray(source_support, float) - summed_support)
            support_source_collision = source_support_collision
            support_replay_collision = _sum_by_row(
                _read(replay, "support_collision").astype(int), source_rows, frame_count)
            self_replay_collision = _sum_by_row(
                _read(replay, "self_collision").astype(int), source_rows, frame_count)
            bilateral_source = source_bilateral
            bilateral_replay = _sum_by_row(
                _read(replay, "bilateral_contact").astype(int), source_rows, frame_count)
        contact_counts_match = np.array_equal(
            np.asarray(support_source_collision), np.asarray(support_replay_collision))
        contact_counts_match &= np.array_equal(
            np.asarray(source_self_collision), np.asarray(self_replay_collision))
        if bilateral_source is not None:
            contact_counts_match &= np.array_equal(
                np.asarray(bilateral_source), np.asarray(bilateral_replay))
        replay_initial = h["replay/initial_state"]
        initial_equal = all(
            np.array_equal(_read(h["initial"], key), _read(replay_initial, key), equal_nan=True)
            for key in ("initial_robot_qpos", "initial_robot_qvel", "initial_object_pose",
                        "initial_object_linear_velocity_m_s", "initial_object_angular_velocity_rad_s"))
        initial_equal &= np.array_equal(
            _read(h["initial"], "initial_robot_joint_names").astype(str),
            _read(replay_initial, "initial_robot_joint_names").astype(str))
        replay_receipt = json.loads(_read(h["replay"], "receipt_json"))
        commands_equal = (replay_receipt.get("source_trace_sha256") == h.attrs.get("source_trace_sha256")
                          and replay_receipt.get("pair_sha256") == h.attrs.get("pair_sha256")
                          and replay_receipt.get("geometry_sha256") == h.attrs.get("geometry_sha256")
                          and replay_receipt.get("command_sha256") == h.attrs.get("command_sha256"))
        source_task_outcome = str(h.attrs.get("source_task_outcome", "not_reported"))
        source_task_pass = source_task_outcome == "pass"
    criteria = {
        "same_initial_state": bool(initial_equal),
        "same_issued_commands": bool(commands_equal),
        "joint_state_within_tolerance": bool(q_limits_pass),
        "object_pose_within_tolerance": (
            object_drift["max_position_mm"] <= body_pos_tol_mm
            and object_drift["max_rotation_deg"] <= body_rot_tol_deg),
        "physical_contact_counts_match": bool(contact_counts_match),
    }
    report.update(
        measurement_resolution=measurement_resolution,
        source_task_outcome=source_task_outcome,
        source_task_physical_pass=source_task_pass,
        full_training_success_claimed=False,
        training_acceptance_assessed=False,
        qualification_note=("Issued-drive equivalence and the public physical outcome are reported separately; "
                           "posture/joint diagnostic gates are outside this check."),
        same_drive_replay_equivalence_pass=all(criteria.values()),
        criteria=criteria,
        rows_compared=len(source_q),
        substeps_replayed=len(replay_q_all),
        joint_state_drift_by_name=q_by_joint,
        object_pose_drift=object_drift,
        max_support_impulse_delta_ns=float(np.max(support_delta, initial=0.)),
        support_collision_source_total=int(np.sum(support_source_collision)),
        support_collision_replay_total=int(np.sum(support_replay_collision)),
        self_collision_source_total=int(np.sum(source_self_collision)),
        self_collision_replay_total=int(np.sum(self_replay_collision)),
        bilateral_contact_source_total=(int(np.sum(bilateral_source)) if bilateral_source is not None else None),
        bilateral_contact_replay_total=(int(np.sum(bilateral_replay)) if bilateral_replay is not None else None),
    )
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode_hdf5", type=Path)
    p.add_argument("comparison_json", type=Path)
    p.add_argument("--joint-rot-tol-rad", type=float, default=1e-3)
    p.add_argument("--joint-pos-tol-mm", type=float, default=.5)
    p.add_argument("--body-pos-tol-mm", type=float, default=.5)
    p.add_argument("--body-rot-tol-deg", type=float, default=.2)
    args = p.parse_args()
    report = compare(args.episode_hdf5, args.comparison_json,
                     joint_rot_tol_rad=args.joint_rot_tol_rad,
                     joint_pos_tol_mm=args.joint_pos_tol_mm,
                     body_pos_tol_mm=args.body_pos_tol_mm,
                     body_rot_tol_deg=args.body_rot_tol_deg)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["same_drive_replay_equivalence_pass"] else 2)


if __name__ == "__main__":
    main()
