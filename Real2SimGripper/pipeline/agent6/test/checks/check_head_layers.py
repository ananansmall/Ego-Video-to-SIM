#!/usr/bin/env python3
"""Compare planned, issued, actual, rendered, and endpoint head poses per replay row."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from r1_camera_yaw import find_default_urdf, joint_origin, joint_motion

MOUNT = np.eye(4)
MOUNT[:3, :3] = [[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]]


def se2_pose(base):
    x, y, yaw = map(float, base)
    c, s = np.cos(yaw), np.sin(yaw)
    pose = np.eye(4)
    pose[:3, :3] = [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]
    pose[:2, 3] = [x, y]
    return pose


def head_chain(urdf):
    joints = {j.find("child").get("link"): j for j in ET.parse(urdf).findall("joint")}
    chain = []
    link = "zed_link"
    while link != "base_link":
        joint = joints[link]
        chain.append(joint)
        link = joint.find("parent").get("link")
    return chain


def fk_head(base, q, names, chain):
    name_index = {name: i for i, name in enumerate(names)}
    pose = se2_pose(base)
    for joint in reversed(chain):
        kind = joint.get("type")
        if kind not in ("fixed", "revolute", "continuous"):
            raise ValueError(f"Unsupported head-chain joint {kind}")
        pose = pose @ np.asarray(joint_origin(joint), dtype=float)
        if kind != "fixed":
            name = joint.get("name")
            if name not in name_index:
                raise ValueError(f"Missing head-chain joint value {name}")
            pose = pose @ np.asarray(joint_motion(joint, q[name_index[name]]), dtype=float)
    return pose


def pose_delta(a, b):
    position_mm = 1000. * np.linalg.norm(a[:3, 3] - b[:3, 3])
    angle_deg = np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())
    return float(position_mm), float(angle_deg)


def project(pose, point, intrinsic):
    ray = pose[:3, :3].T @ (point - pose[:3, 3])
    if ray[2] <= 0.:
        return None
    return ((intrinsic @ ray)[:2] / ray[2]).tolist()


def pose_values(pose):
    forward = pose[:3, 2]
    yaw = np.degrees(np.arctan2(forward[1], forward[0]))
    pitch = np.degrees(np.arctan2(forward[2], np.hypot(forward[0], forward[1])))
    return {
        "head_x_m": float(pose[0, 3]), "head_y_m": float(pose[1, 3]),
        "head_z_m": float(pose[2, 3]), "forward_x": float(forward[0]),
        "forward_y": float(forward[1]), "forward_z": float(forward[2]),
        "head_yaw_deg": float(yaw), "head_pitch_deg": float(pitch),
        "head_pose_world_json": json.dumps(pose.tolist(), separators=(",", ":"), allow_nan=False),
    }


def read_sidecars(sidecar_dir, frames, times, trace, names):
    paths = sorted(sidecar_dir.glob("lower_ik_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No lower_ik_*.npz sidecars in {sidecar_dir}")
    plan = {}
    lower_starts = []
    expected_pair = str(np.asarray(trace["loaded_pair_sha256"]).item())
    name_index = {name: i for i, name in enumerate(names)}
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            required = ("lower_start_row", "source_frames", "source_time_frames",
                        "base_world_se2", "q_plan", "joint_names", "loaded_pair_sha256")
            missing = [key for key in required if key not in z]
            if missing:
                raise ValueError(f"{path} misses {missing}")
            pair = str(np.asarray(z["loaded_pair_sha256"]).item())
            if pair != expected_pair:
                raise ValueError(f"{path} input pair does not match the recorded episode")
            start = int(np.asarray(z["lower_start_row"]).item())
            side_frames = np.asarray(z["source_frames"], dtype=np.int64)
            side_times = np.asarray(z["source_time_frames"], dtype=float)
            base = np.asarray(z["base_world_se2"], dtype=float)
            arm = np.asarray(z["q_plan"], dtype=float)
            arm_names = np.asarray(z["joint_names"]).astype(str).tolist()
            if (base.shape != (len(side_times), 3) or arm.shape != (len(side_times), len(arm_names))
                    or side_frames.shape != side_times.shape):
                raise ValueError(f"{path} has inconsistent sidecar shapes")
            if any(name not in name_index for name in arm_names):
                raise ValueError(f"{path} joint_names do not match the episode")
            idxs = []
            for frame, time in zip(side_frames, side_times):
                match = np.flatnonzero((frames == frame) & np.isclose(times, time, atol=1e-7, rtol=0.))
                if len(match) != 1:
                    raise ValueError(f"{path} row {frame}/{time} maps to {len(match)} episode rows")
                idxs.append(int(match[0]))
            if idxs and idxs[0] != start:
                raise ValueError(f"{path} starts at episode row {idxs[0]}, metadata says {start}")
            lower_starts.append((start, path.name))
            for j, row in enumerate(idxs):
                plan[row] = {
                    "base": base[j].copy(), "arm": arm[j].copy(),
                    "arm_names": arm_names, "source": path.name, "start": start,
                }
    return plan, paths, lower_starts


def inspect(case_dir, sidecar_dir, output, urdf):
    case_name = case_dir.name
    with np.load(case_dir / "episode/evidence/multicontact_trace.npz", allow_pickle=False) as z:
        trace = {key: z[key] for key in ("loaded_pair_sha256", "source_frames", "source_time_frames", "q_actual", "base_world_se2", "base_world_se2_target", "arm_joint_indices", "arm_joint_targets", "terminal_hold_rows")}
    with h5py.File(case_dir / "episode/episode.hdf5") as h:
        joint_names = h["state/joint_names"].asstr()[:].tolist()
        q_h5 = h["state/q_actual"][:]
        base_h5 = h["state/base_world_se2"][:]
        frames_h5 = h["timeline/execution_frame"][:]
        times_h5 = h["timeline/source_time_frames"][:]
        rendered_sapien = h["vision/T_world_head_sapien"][:]
        intrinsic = h["vision/K_head"][:]
        objects = h["object/T_world_object"][:, :3, 3]
    frames = np.asarray(trace["source_frames"], dtype=np.int64)
    times = np.asarray(trace["source_time_frames"], dtype=float)
    q_actual = np.asarray(trace["q_actual"], dtype=float)
    base_actual = np.asarray(trace["base_world_se2"], dtype=float)
    base_issued = np.asarray(trace["base_world_se2_target"], dtype=float)
    arm_indices = np.asarray(trace["arm_joint_indices"], dtype=int)
    issued_arm = np.asarray(trace["arm_joint_targets"], dtype=float)
    n = len(frames)
    if (frames.shape != frames_h5.shape or q_actual.shape != q_h5.shape
            or base_actual.shape != base_h5.shape or rendered_sapien.shape != (n, 4, 4)):
        raise ValueError("Episode and trace row shapes do not match")
    np.testing.assert_array_equal(frames, frames_h5)
    np.testing.assert_allclose(times, times_h5, atol=1e-8, rtol=0.)
    np.testing.assert_allclose(q_actual, q_h5, atol=1e-9, rtol=0.)
    np.testing.assert_allclose(base_actual, base_h5, atol=1e-9, rtol=0.)
    chain = head_chain(urdf)
    head_joint_names = {j.get("name") for j in chain if j.get("type") != "fixed"}
    issued_names = [joint_names[i] for i in arm_indices]
    if not head_joint_names.issubset(set(issued_names)):
        raise ValueError(f"Issued targets omit head-chain joints: {sorted(head_joint_names-set(issued_names))}")
    plan, sidecar_paths, lower_starts = read_sidecars(
        sidecar_dir, frames, times, trace, joint_names)
    for item in plan.values():
        if not head_joint_names.issubset(set(item["arm_names"])):
            raise ValueError(f"Sidecar omits head-chain joints: {sorted(head_joint_names-set(item['arm_names']))}")
    rendered_optical = rendered_sapien @ MOUNT.T
    fk_actual_optical = np.asarray([
        fk_head(base_actual[i], q_actual[i], joint_names, chain) for i in range(n)
    ])
    fk_actual_sapien = fk_actual_optical @ MOUNT
    camera_position_error = np.linalg.norm(fk_actual_sapien[:, :3, 3] - rendered_sapien[:, :3, 3], axis=1) * 1000.
    camera_rotation_error = np.degrees(Rotation.from_matrix(
        fk_actual_sapien[:, :3, :3].transpose(0, 2, 1) @ rendered_sapien[:, :3, :3]
    ).magnitude())
    if camera_position_error.max() > 0.01 or camera_rotation_error.max() > 0.001:
        raise ValueError("Actual URDF FK does not match the rendered head-camera pose")

    issued_q = q_actual.copy()
    issued_q[:, arm_indices] = issued_arm
    fk_issued_optical = np.asarray([
        fk_head(base_issued[i], issued_q[i], joint_names, chain) for i in range(n)
    ])
    fk_plan_optical = [None] * n
    pred_verdict = json.loads((case_dir / "prediction-replay/verdict.json").read_text())
    trial, = pred_verdict["release_station_trials"]
    selected = trial["selected_delta_rad"]
    candidate = next(c for c in trial["candidates"]
                     if np.isclose(c["yaw_delta_rad"], selected, atol=1e-12, rtol=0.))
    endpoint_pose = np.asarray(candidate["T_world_head_optical"], dtype=float)
    endpoint_goal = np.asarray(trial["goal_center_world_m"], dtype=float)
    goal_source_frame = int(trial["goal_source_frame"])
    report = json.loads((case_dir / "release_prediction.json").read_text())
    reported_rows = {int(row["frame"]): row for row in report["rows"]}
    predicted_uv = project(endpoint_pose, endpoint_goal, intrinsic)
    if predicted_uv is None:
        raise ValueError("Endpoint prediction puts the goal behind the camera")
    np.testing.assert_allclose(predicted_uv, report["predicted_head_goal_uv"], atol=1e-5, rtol=0.)
    if int(report["goal_source_frame"]) != goal_source_frame:
        raise ValueError("Endpoint prediction and release report source frames differ")

    fields = [
        "case", "row", "source_frame", "source_time_frame", "layer", "pose_frame",
        "pose_source_frame", "pose_valid", "base_world_se2_json", "q_joint_names_json",
        "q_arm_joint_names_json", "q_arm_rad_json", "q_rad_json", "sidecar",
        "head_x_m", "head_y_m", "head_z_m", "forward_x", "forward_y", "forward_z",
        "head_yaw_deg", "head_pitch_deg", "head_pose_world_json",
        "camera_pose_world_json", "delta_to_issued_position_mm", "delta_to_issued_angle_deg",
        "delta_to_actual_position_mm", "delta_to_actual_angle_deg",
        "delta_to_rendered_optical_position_mm", "delta_to_rendered_optical_angle_deg",
        "delta_to_rendered_camera_position_mm", "delta_to_rendered_camera_angle_deg",
        "endpoint_goal_source_frame", "endpoint_goal_world_json",
        "endpoint_predicted_goal_uv_json", "endpoint_rendered_goal_uv_json",
        "endpoint_rendered_object_uv_json", "endpoint_center_in_view",
        "endpoint_visible_pixels", "endpoint_report_position_mm", "endpoint_report_angle_deg",
    ]
    rows = []
    for i in range(n):
        layer_poses = {
            "actual": (
                fk_actual_optical[i], base_actual[i], q_actual[i], joint_names,
                q_actual[i, arm_indices], issued_names, ""),
            "issued": (
                fk_issued_optical[i], base_issued[i], issued_q[i], joint_names,
                issued_arm[i], issued_names, ""),
            "rendered": (
                rendered_optical[i], base_actual[i], None, [], [], [], ""),
        }
        if i in plan:
            item = plan[i]
            q_plan = q_actual[i].copy()
            for name, value in zip(item["arm_names"], item["arm"]):
                q_plan[joint_names.index(name)] = value
            fk_plan_optical[i] = fk_head(item["base"], q_plan, joint_names, chain)
            layer_poses["q_plan"] = (
                fk_plan_optical[i], item["base"], q_plan, joint_names,
                item["arm"], item["arm_names"], item["source"])
        else:
            layer_poses["q_plan"] = None

        for layer in ("q_plan", "issued", "actual", "rendered"):
            value = layer_poses[layer]
            if value is None:
                missing_layer = ("q_plan_missing_after_sidecar" if i > max(plan)
                                 else "q_plan_missing_before_sidecar")
                rows.append({
                    "case": case_name, "row": i, "source_frame": int(frames[i]),
                    "source_time_frame": float(times[i]), "layer": missing_layer,
                    "pose_frame": "head_optical", "pose_valid": False,
                })
                continue
            if layer == "q_plan":
                optical_pose, base, q_full, q_full_names, q_arm, q_arm_names, sidecar = value
            else:
                optical_pose, base, q_full, q_full_names, q_arm, q_arm_names, sidecar = value
            camera_pose = optical_pose @ MOUNT
            d_issued = pose_delta(optical_pose, fk_issued_optical[i])
            d_actual = pose_delta(optical_pose, fk_actual_optical[i])
            d_render_optical = pose_delta(optical_pose, rendered_optical[i])
            d_render_camera = pose_delta(camera_pose, rendered_sapien[i])
            row = {
                "case": case_name, "row": i, "source_frame": int(frames[i]),
                "source_time_frame": float(times[i]), "layer": layer,
                "pose_frame": "head_optical", "pose_source_frame": int(frames[i]),
                "pose_valid": True, "base_world_se2_json": json.dumps(np.asarray(base).tolist()),
                "q_joint_names_json": json.dumps(q_full_names),
                "q_arm_joint_names_json": json.dumps(q_arm_names),
                "q_arm_rad_json": json.dumps(np.asarray(q_arm).tolist()),
                "q_rad_json": (json.dumps(np.asarray(q_full).tolist()) if q_full is not None else ""),
                "sidecar": sidecar,
                **pose_values(optical_pose),
                "camera_pose_world_json": json.dumps(camera_pose.tolist(), separators=(",", ":")),
                "delta_to_issued_position_mm": d_issued[0], "delta_to_issued_angle_deg": d_issued[1],
                "delta_to_actual_position_mm": d_actual[0], "delta_to_actual_angle_deg": d_actual[1],
                "delta_to_rendered_optical_position_mm": d_render_optical[0],
                "delta_to_rendered_optical_angle_deg": d_render_optical[1],
                "delta_to_rendered_camera_position_mm": d_render_camera[0],
                "delta_to_rendered_camera_angle_deg": d_render_camera[1],
            }
            rows.append(row)

    endpoint_rows = []
    for frame, observed in sorted(reported_rows.items()):
        matches = np.flatnonzero(frames == frame)
        if len(matches) != 1:
            raise ValueError(f"Endpoint release frame {frame} maps to {len(matches)} replay rows")
        i = int(matches[0])
        render_pose = rendered_optical[i]
        delta = pose_delta(endpoint_pose, render_pose)
        measured_goal_uv = project(render_pose, endpoint_goal, intrinsic)
        measured_object_uv = project(render_pose, objects[i], intrinsic)
        if measured_goal_uv is None:
            measured_goal_uv = []
        if measured_object_uv is None:
            measured_object_uv = []
        if measured_goal_uv:
            np.testing.assert_allclose(measured_goal_uv, observed["measured_head_goal_uv"], atol=1e-4, rtol=0.)
        np.testing.assert_allclose(delta[0], observed["head_position_difference_mm"], atol=1e-3, rtol=0.)
        np.testing.assert_allclose(delta[1], observed["head_angle_difference_deg"], atol=1e-3, rtol=0.)
        d_issued = pose_delta(endpoint_pose, fk_issued_optical[i])
        d_camera = pose_delta(endpoint_pose @ MOUNT, rendered_sapien[i])
        endpoint_row = {
            "case": case_name, "row": i, "source_frame": frame,
            "source_time_frame": float(times[i]), "layer": "endpoint_prediction",
            "pose_frame": "head_optical", "pose_source_frame": goal_source_frame,
            "pose_valid": True, "base_world_se2_json": "", "q_joint_names_json": "",
            "q_arm_joint_names_json": "", "q_arm_rad_json": "", "q_rad_json": "", "sidecar": "",
            **pose_values(endpoint_pose),
            "camera_pose_world_json": json.dumps((endpoint_pose @ MOUNT).tolist(), separators=(",", ":")),
            "delta_to_issued_position_mm": d_issued[0], "delta_to_issued_angle_deg": d_issued[1],
            "delta_to_actual_position_mm": delta[0], "delta_to_actual_angle_deg": delta[1],
            "delta_to_rendered_optical_position_mm": delta[0],
            "delta_to_rendered_optical_angle_deg": delta[1],
            "delta_to_rendered_camera_position_mm": d_camera[0],
            "delta_to_rendered_camera_angle_deg": d_camera[1],
            "endpoint_goal_source_frame": goal_source_frame,
            "endpoint_goal_world_json": json.dumps(endpoint_goal.tolist()),
            "endpoint_predicted_goal_uv_json": json.dumps(predicted_uv),
            "endpoint_rendered_goal_uv_json": json.dumps(measured_goal_uv),
            "endpoint_rendered_object_uv_json": json.dumps(observed["measured_head_object_uv"]),
            "endpoint_center_in_view": observed["center_in_view"],
            "endpoint_visible_pixels": observed["visible_pixels"],
            "endpoint_report_position_mm": observed["head_position_difference_mm"],
            "endpoint_report_angle_deg": observed["head_angle_difference_deg"],
        }
        rows.append(endpoint_row)
        issued_to_actual = pose_delta(fk_issued_optical[i], fk_actual_optical[i])
        plan_to_issued = (pose_delta(fk_plan_optical[i], fk_issued_optical[i])
                          if fk_plan_optical[i] is not None else None)
        endpoint_rows.append({
            "frame": frame, "row": i, "plan_to_issued": plan_to_issued,
            "issued_to_actual": issued_to_actual, "endpoint_to_rendered": delta,
            "actual_fk_to_rendered_camera_mm": float(camera_position_error[i]),
            "actual_fk_to_rendered_camera_deg": float(camera_rotation_error[i]),
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return {
        "case": case_name, "output": str(output), "rows": len(rows),
        "episode_rows": n, "planned_rows": len(plan), "missing_plan_rows": n-len(plan),
        "sidecars": [str(p) for p in sidecar_paths], "lower_starts": lower_starts,
        "max_actual_fk_camera_position_mm": float(camera_position_error.max()),
        "max_actual_fk_camera_angle_deg": float(camera_rotation_error.max()),
        "release_rows": endpoint_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--sidecar-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--urdf", type=Path, default=find_default_urdf())
    args = parser.parse_args()
    case_dir = args.case.resolve()
    result = inspect(case_dir, args.sidecar_dir or case_dir / "layer_replay",
                     args.output or case_dir / "head_layers.csv", args.urdf.resolve())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()