#!/usr/bin/env python3
"""Compare same-command synthetic R1 physics replays over every measured row."""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def _strings(values):
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in np.asarray(values).reshape(-1)]


def _angle_deg(a, b):
    # from_matrix projects rounded float32 matrices onto SO(3) before the
    # relative quaternion angle, so identical stored rotations remain zero.
    first = Rotation.from_matrix(np.asarray(a, dtype=np.float64)[..., :3, :3])
    second = Rotation.from_matrix(np.asarray(b, dtype=np.float64)[..., :3, :3])
    return np.degrees((first.inv() * second).magnitude())


def _pose_drift(a, b):
    position = np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1) * 1000.
    angle = _angle_deg(a, b)
    peak_p, peak_r = int(position.argmax()), int(angle.argmax())
    return dict(max_position_mm=float(position[peak_p]), position_peak_replay_row=peak_p,
                max_rotation_deg=float(angle[peak_r]), rotation_peak_replay_row=peak_r)


def _camera_motion(poses):
    pos = poses[:, :3, 3]
    if len(poses) < 2:
        return dict(rows=len(poses), path_length_mm=0., span_mm=0., max_step_rotation_deg=0.)
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1) * 1000.
    turns = _angle_deg(poses[:-1], poses[1:])
    return dict(rows=len(poses), path_length_mm=float(steps.sum()),
                span_mm=float(np.linalg.norm(pos[-1] - pos[0]) * 1000.),
                max_step_mm=float(steps.max(initial=0.)),
                max_step_rotation_deg=float(turns.max(initial=0.)))


def _image_diff(a, b, n):
    means = []
    for row in range(n):
        first = cv2.imdecode(np.asarray(a[row], np.uint8), cv2.IMREAD_COLOR)
        second = cv2.imdecode(np.asarray(b[row], np.uint8), cv2.IMREAD_COLOR)
        if first is None or second is None or first.shape != second.shape:
            raise ValueError(f"camera JPEG decode/shape mismatch at replay row {row}")
        means.append(float(np.abs(first.astype(np.int16) - second.astype(np.int16)).mean()))
    return dict(rows=len(means), mean_abs_pixel_delta=float(np.mean(means)),
                max_frame_mean_abs_pixel_delta=float(np.max(means, initial=0.)))


def _read_json(hdf, path):
    return json.loads(hdf[path].asstr()[()])


def _same_inputs(base, replay):
    reasons = []
    for attr in ("geometry_sha256", "hand_sha256"):
        if base.attrs.get(attr) != replay.attrs.get(attr):
            reasons.append(f"{attr} differs")
    exact_paths = (
        "timeline/source_row", "timeline/phase", "state/joint_names",
        "state/initial_q", "object/T_initial_object", "action/joint_targets",
        "physics/substeps_per_row", "vision/camera_names",
    )
    for path in exact_paths:
        if path not in base or path not in replay:
            reasons.append(f"missing {path}")
            continue
        left = base[path].asstr()[:] if base[path].dtype.kind in "OSU" else base[path][:]
        right = replay[path].asstr()[:] if replay[path].dtype.kind in "OSU" else replay[path][:]
        if left.shape != right.shape or not np.array_equal(left, right):
            reasons.append(f"{path} differs")
    for path in ("timeline/sim_time_s",):
        if path not in base or path not in replay or not np.array_equal(base[path][:], replay[path][:]):
            reasons.append(f"{path} differs")
    names_a, names_b = _strings(base["vision/camera_names"][:]), _strings(replay["vision/camera_names"][:])
    if names_a != names_b:
        return reasons + ["camera names differ"], names_a, names_b
    for name in names_a:
        for key in ("intrinsic_matrix", "camera_wh"):
            a, b = base[f"vision/{name}/{key}"][:], replay[f"vision/{name}/{key}"][:]
            if a.shape != b.shape or not np.array_equal(a, b):
                reasons.append(f"vision/{name}/{key} differs")
    result_a, result_b = _read_json(base, "events/result_json"), _read_json(replay, "events/result_json")
    if result_b.get("mode") != "replay_saved_commands":
        reasons.append("replay mode is not replay_saved_commands")
    if result_b.get("replay_parent_trace_sha256") != base.attrs.get("trace_sha256"):
        reasons.append("replay does not name the baseline trace as its command parent")
    return reasons, names_a, names_b


def compare(baseline_path, replay_path, output_path, joint_tol_rad=1e-3,
            body_pose_tol_mm=.5, body_angle_tol_deg=.2,
            camera_pose_tol_mm=.1, camera_angle_tol_deg=.02):
    report = {"profile": "synthetic-turn-r1-v1", "baseline": str(baseline_path),
              "replay": str(replay_path),
              "tolerances": {"joint_drift_rad": joint_tol_rad,
                             "body_pose_position_mm": body_pose_tol_mm,
                             "body_pose_rotation_deg": body_angle_tol_deg,
                             "camera_pose_position_mm": camera_pose_tol_mm,
                              "camera_pose_rotation_deg": camera_angle_tol_deg,
                             "planar_translation_drift_m": body_pose_tol_mm / 1000.}}
    with h5py.File(baseline_path, "r") as base, h5py.File(replay_path, "r") as replay:
        if base.attrs.get("profile") != "synthetic-turn-r1-v1" or replay.attrs.get("profile") != "synthetic-turn-r1-v1":
            raise ValueError("episode profile mismatch")
        reasons, names_a, names_b = _same_inputs(base, replay)
        if reasons:
            report.update(status="rejected", same_command_inputs=False, blockers=reasons,
                          comparison_pass=False)
        else:
            n = base["timeline/replay_row"].shape[0]
            qdelta = np.abs(base["state/q_actual"][:] - replay["state/q_actual"][:])
            joint_names = _strings(base["state/joint_names"][:])
            q_peak = np.unravel_index(int(qdelta.argmax()), qdelta.shape)
            prismatic = {"planar_joint_x", "planar_joint_y"}
            units = {name: ("m" if name in prismatic else "rad") for name in joint_names}
            per_joint = {name: {"max_abs_delta": float(qdelta[:, i].max(initial=0.)),
                                "unit": units[name]} for i, name in enumerate(joint_names)}
            state = {"rows": n, "max_joint_drift_native_units": float(qdelta[q_peak]),
                     "joint_name": joint_names[q_peak[1]],
                     "joint_unit": units[joint_names[q_peak[1]]],
                     "peak_replay_row": int(q_peak[0]),
                     "per_joint_max_abs_drift": per_joint}
            object_drift = _pose_drift(base["object/T_world_object"][:], replay["object/T_world_object"][:])
            pads = {}
            for side in ("right", "left"):
                pads[side] = _pose_drift(base[f"state/{side}_pad_world"][:],
                                         replay[f"state/{side}_pad_world"][:])
            contacts_a = base["physics/timing_and_contact"][:]
            contacts_b = replay["physics/timing_and_contact"][:]
            columns = _strings(base["physics/contact_columns"][:])
            contact_delta = {name: float(np.max(np.abs(contacts_a[:, i] - contacts_b[:, i]), initial=0.))
                             for i, name in enumerate(columns)}
            camera_report, camera_pass = {}, True
            for name in names_a:
                poses_a = base[f"vision/{name}/T_world_camera"][:]
                poses_b = replay[f"vision/{name}/T_world_camera"][:]
                drift = _pose_drift(poses_a, poses_b)
                motion = dict(baseline=_camera_motion(poses_a), replay=_camera_motion(poses_b))
                image = _image_diff(base[f"vision/{name}/colors"], replay[f"vision/{name}/colors"], n)
                camera_report[name] = dict(replay_pose_drift=drift, temporal_motion=motion, rendered_image_delta=image)
                camera_pass &= (drift["max_position_mm"] <= camera_pose_tol_mm
                                and drift["max_rotation_deg"] <= camera_angle_tol_deg)
            result_a, result_b = _read_json(base, "events/result_json"), _read_json(replay, "events/result_json")
            transport_a = _read_json(base, "provenance/transport_json")
            transport_b = _read_json(replay, "provenance/transport_json")
            event_keys = ("bilateral_confirmed_row", "real_lift_row", "turn_start_row",
                          "measured_open_row", "rear_loaded_before_open")
            event_match = all(result_a.get("phase_events", {}).get(key) ==
                              result_b.get("phase_events", {}).get(key) for key in event_keys)
            both_physical = bool(base.attrs["physical_pass"] and replay.attrs["physical_pass"])
            no_collisions = all(int(r.get("robot_support_collision_substeps", -1)) == 0
                                and int(r.get("robot_self_contact_substeps", -1)) == 0
                                for r in (result_a, result_b))
            transport = bool(transport_a.get("transport_observed") and transport_b.get("transport_observed"))
            criteria = {
                "same_command_inputs": True,
                "joint_drift_within_tolerance": all(
                    value["max_abs_delta"] <= (body_pose_tol_mm / 1000. if value["unit"] == "m"
                                                else joint_tol_rad)
                    for value in per_joint.values()),
                "object_pose_within_tolerance": (object_drift["max_position_mm"] <= body_pose_tol_mm
                                                  and object_drift["max_rotation_deg"] <= body_angle_tol_deg),
                "both_wrist_poses_within_tolerance": all(
                    v["max_position_mm"] <= body_pose_tol_mm and v["max_rotation_deg"] <= body_angle_tol_deg
                    for v in pads.values()),
                "camera_states_within_tolerance": bool(camera_pass),
                "physical_pass_both": both_physical,
                "phase_events_match": bool(event_match),
                "no_support_or_self_collisions": bool(no_collisions),
                "transport_observed_both": transport,
            }
            report.update(status="compared", same_command_inputs=True, state_drift=state,
                          object_pose_drift=object_drift, wrist_pose_drift=pads,
                          contact_column_max_abs_delta=contact_delta, cameras=camera_report,
                          result_outcomes={"baseline": result_a, "replay": result_b},
                          criteria=criteria, comparison_pass=all(criteria.values()))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline_episode", type=Path)
    p.add_argument("replay_episode", type=Path)
    p.add_argument("comparison_json", type=Path)
    p.add_argument("--joint-tol-rad", type=float, default=1e-3)
    p.add_argument("--body-pose-tol-mm", type=float, default=.5)
    p.add_argument("--body-angle-tol-deg", type=float, default=.2)
    p.add_argument("--camera-pose-tol-mm", type=float, default=.1)
    p.add_argument("--camera-angle-tol-deg", type=float, default=.02)
    a = p.parse_args()
    report = compare(a.baseline_episode, a.replay_episode, a.comparison_json,
                     a.joint_tol_rad, a.body_pose_tol_mm, a.body_angle_tol_deg,
                     a.camera_pose_tol_mm, a.camera_angle_tol_deg)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["comparison_pass"] else 2)


if __name__ == "__main__":
    main()
