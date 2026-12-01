#!/usr/bin/env python3
import importlib.util
import json
from pathlib import Path
import numpy as np

RUN = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf")
spec = importlib.util.spec_from_file_location("isolated_runtime_replay", RUN / "runtime_replay.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
package = RUN / "package"
geometry = json.loads((package / "geometry.json").read_text())
scene_asset = Path(geometry["full_scene"]["scene_asset_dir"])
scene, robot, _ = runner.build_scene(geometry["supports"], planar_base=True, scene_meshes=scene_asset)
link = robot.find_link_by_name("right_gripper_link")
pad_fwd = runner.rg.PAD_FWD

def pad_fk(qposes):
    positions = []
    rotations = []
    for q in qposes:
        robot.set_root_pose(runner.sapien.Pose())
        robot.set_qpos(q)
        hand = link.get_entity_pose().to_transformation_matrix()
        positions.append(hand[:3, 3] + pad_fwd * hand[:3, 0])
        rotations.append(hand[:3, :3])
    return np.asarray(positions), np.asarray(rotations)

def summarize(x):
    x = np.asarray(x, dtype=float)
    return {"p50": float(np.quantile(x, .50)), "p95": float(np.quantile(x, .95)),
            "max": float(np.max(x))}

def path_metrics(position, rotation, time_s, source_frames):
    v = np.gradient(position, time_s, axis=0, edge_order=2)
    a = np.gradient(v, time_s, axis=0, edge_order=2)
    j = np.gradient(a, time_s, axis=0, edge_order=2)
    relative = np.swapaxes(rotation[:-1], 1, 2) @ rotation[1:]
    interval_time = np.diff(time_s)
    omega = runner.Rotation.from_matrix(relative).as_rotvec() / interval_time[:, None]
    middle_time = (time_s[:-1] + time_s[1:]) / 2
    middle_frame = (source_frames[:-1] + source_frames[1:]) / 2
    alpha = np.gradient(omega, middle_time, axis=0, edge_order=2)
    angular_jerk = np.gradient(alpha, middle_time, axis=0, edge_order=2)
    window = (source_frames >= 499) & (source_frames <= 520)
    angular_window = (middle_frame >= 499) & (middle_frame <= 520)
    return {
        "window_source_frames": [499, 520],
        "sample_count": int(len(time_s)),
        "time_span_s": [float(time_s[0]), float(time_s[-1])],
        "position_speed_mm_s": summarize(np.linalg.norm(v[window], axis=1) * 1000),
        "position_acceleration_mm_s2": summarize(np.linalg.norm(a[window], axis=1) * 1000),
        "position_jerk_mm_s3": summarize(np.linalg.norm(j[window], axis=1) * 1000),
        "angular_speed_deg_s": summarize(np.linalg.norm(omega[angular_window], axis=1) * 180 / np.pi),
        "angular_acceleration_deg_s2": summarize(np.linalg.norm(alpha[angular_window], axis=1) * 180 / np.pi),
        "angular_jerk_deg_s3": summarize(np.linalg.norm(angular_jerk[angular_window], axis=1) * 180 / np.pi)
    }

results = {
    "scope": "250 Hz wrist-pad FK reconstructed from the recorded SAPIEN qpos and controller commands; derivatives use each recorded result_time_s sample.",
    "runs": {}
}
for name in ("legacy", "hermite"):
    with np.load(RUN / name / "controller_io.npz") as z:
        time_s = z["result_time_s"].astype(float)
        source_frames = z["source_frame"].astype(float)
        actual_q = z["qpos_out"].astype(float)
        command_q = actual_q.copy()
        command_q[:, z["arm_indices"].astype(int)] = z["arm_position_cmd"]
        command_q[:, z["finger_indices"].astype(int)] = z["finger_position_cmd"]
        command_q[:, z["planar_indices"].astype(int)] = z["planar_position_cmd"]
        assert np.all(np.diff(time_s) > 0)
        actual_pos, actual_rot = pad_fk(actual_q)
        command_pos, command_rot = pad_fk(command_q)
    results["runs"][name] = {
        "actual_wrist_pad": path_metrics(actual_pos, actual_rot, time_s, source_frames),
        "commanded_wrist_pad": path_metrics(command_pos, command_rot, time_s, source_frames)
    }
out = RUN / "substep_wrist_metrics.json"
out.write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))

