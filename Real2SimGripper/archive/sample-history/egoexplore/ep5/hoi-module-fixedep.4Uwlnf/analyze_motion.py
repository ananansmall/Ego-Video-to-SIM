#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
RUN = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf")
DT = 1 / 250
WINDOW = (499, 520)
HOLD = (426, 599)

def stats(x):
    x = np.asarray(x, dtype=float)
    return {"p50": float(np.quantile(x, .50)), "p95": float(np.quantile(x, .95)),
            "max": float(np.max(x))}

def motion_metrics(points, time_s, frames):
    velocity = np.gradient(points, time_s, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, time_s, axis=0, edge_order=2)
    jerk = np.gradient(acceleration, time_s, axis=0, edge_order=2)
    whole = np.ones(len(frames), dtype=bool)
    window = (frames >= WINDOW[0]) & (frames <= WINDOW[1])
    return {
        "all_frames": {
            "speed_mm_s": stats(np.linalg.norm(velocity[whole], axis=1) * 1000),
            "acceleration_mm_s2": stats(np.linalg.norm(acceleration[whole], axis=1) * 1000),
            "jerk_mm_s3": stats(np.linalg.norm(jerk[whole], axis=1) * 1000)
        },
        "hermite_contact_window": {
            "speed_mm_s": stats(np.linalg.norm(velocity[window], axis=1) * 1000),
            "acceleration_mm_s2": stats(np.linalg.norm(acceleration[window], axis=1) * 1000),
            "jerk_mm_s3": stats(np.linalg.norm(jerk[window], axis=1) * 1000)
        }
    }

def angular_metrics(rot, time_s, frames):
    relative = np.swapaxes(rot[:-1], 1, 2) @ rot[1:]
    dt = np.diff(time_s)
    omega = Rotation.from_matrix(relative).as_rotvec() / dt[:, None]
    tm = (time_s[:-1] + time_s[1:]) / 2
    fm = (frames[:-1] + frames[1:]) / 2
    alpha = np.gradient(omega, tm, axis=0, edge_order=2)
    jerk = np.gradient(alpha, tm, axis=0, edge_order=2)
    window = (fm >= WINDOW[0]) & (fm <= WINDOW[1])
    return {
        "all_frame_intervals": {
            "angular_speed_deg_s": stats(np.linalg.norm(omega, axis=1) * 180 / np.pi),
            "angular_acceleration_deg_s2": stats(np.linalg.norm(alpha, axis=1) * 180 / np.pi),
            "angular_jerk_deg_s3": stats(np.linalg.norm(jerk, axis=1) * 180 / np.pi)
        },
        "hermite_contact_window": {
            "angular_speed_deg_s": stats(np.linalg.norm(omega[window], axis=1) * 180 / np.pi),
            "angular_acceleration_deg_s2": stats(np.linalg.norm(alpha[window], axis=1) * 180 / np.pi),
            "angular_jerk_deg_s3": stats(np.linalg.norm(jerk[window], axis=1) * 180 / np.pi)
        }
    }

def load_run(name, source_fps):
    path = RUN / name
    with np.load(path / "exec_trace.npz") as z:
        frames = z["source_frames"].astype(int)
        steps = z["physics_substeps"].astype(float)
        physical_time = np.cumsum(steps) * DT
        source_time = (frames - frames[0]) / source_fps
        actual = z["actual_pad"]
        target = z["target_pad"]
        p_err = np.linalg.norm(actual[:, :3, 3] - target[:, :3, 3], axis=1) * 1000
        rot_err = Rotation.from_matrix(
            np.swapaxes(actual[:, :3, :3], 1, 2) @ target[:, :3, :3]).magnitude() * 180 / np.pi
        idx_window = (frames >= WINDOW[0]) & (frames <= WINDOW[1])
        hold_mask = (frames >= HOLD[0]) & (frames <= HOLD[1])
        grip_targets = z["finger_joint_targets"]
        held = grip_targets[hold_mask]
        closed = grip_targets[int(np.flatnonzero(frames == HOLD[0])[0])]
        assert np.allclose(held, closed[None, :], atol=1e-12)
        fingers = z["finger_joint_indices"].astype(int)
        q_actual = z["q_actual"][:, fingers]
        grip_actual = q_actual[hold_mask]
        result = {
            "trace_sha256": json.loads((path / "verdict.json").read_text())["trace_sha256"],
            "source_frames": [int(frames[0]), int(frames[-1])],
            "physics_substeps": int(steps.sum()),
            "source_fps": float(source_fps),
            "physical_duration_s": float(physical_time[-1]),
            "source_duration_to_last_frame_s": float(source_time[-1]),
            "last_sample_physical_minus_source_s": float(physical_time[-1] - source_time[-1]),
            "pad_tracking_error_mm": {
                "all_frames": stats(p_err),
                "F499_520": stats(p_err[idx_window])
            },
            "pad_orientation_tracking_error_deg": {
                "all_frames": stats(rot_err),
                "F499_520": stats(rot_err[idx_window])
            },
            "actual_pad_translation_motion": motion_metrics(actual[:, :3, 3], physical_time, frames),
            "actual_pad_rotation_motion": angular_metrics(actual[:, :3, :3], physical_time, frames),
            "grip_target_hold": {
                "source_frames": [HOLD[0], HOLD[1]],
                "closed_target_per_finger_m": closed.tolist(),
                "commands_constant": True,
                "actual_finger_joint_position_range_m": [
                    float(grip_actual.min()), float(grip_actual.max())
                ]
            }
        }
    return result

metadata = json.loads((RUN / "experiment_metadata.json").read_text())
metrics = {
    "scope": "Frame-level measured pad motion differentiated on cumulative PhysX substep timestamps; raw MANO-reference offsets are not scored as tracking errors.",
    "window_source_frames": list(WINDOW),
    "held_target_source_frames": list(HOLD),
    "runs": {name: load_run(name, metadata["source_fps"]) for name in ("legacy", "hermite")}
}
out = RUN / "motion_metrics.json"
out.write_text(json.dumps(metrics, indent=2) + "\n")
print(json.dumps(metrics, indent=2))

