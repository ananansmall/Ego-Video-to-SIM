#!/usr/bin/env python3
"""Build a measured-state HOT3D snapshot with a left-only object contact sweep."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT / "pipeline/shared"), str(ROOT / "pipeline/agent3/stage0"),
                str(ROOT / "pipeline/agent3/stage2")]
import replay_multicontact as r1


def main():
    source = ROOT / "outputs/experiments/observed-hand-object-20261204/neighbor-ik-ab/physics-b/evidence/multicontact_trace.npz"
    package = ROOT / "outputs/experiments/observed-hand-object-20261204/bimanual-dense-package-v2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    target_path = out / "snapshot-issued-drive.npz"
    audit_path = out / "left-ik-audit.csv"
    if target_path.exists() or audit_path.exists():
        raise FileExistsError("snapshot artifacts already exist")
    out.mkdir(parents=True, exist_ok=True)
    with np.load(source, allow_pickle=False) as saved:
        trace = {key: saved[key] for key in (
            "actual_object",
            "actual_pad_left",
            "issued_drive_damping",
            "issued_drive_force_limit",
            "issued_drive_geometry_sha256",
            "issued_drive_joint_names",
            "issued_drive_measured_object_angular_velocity_rad_s",
            "issued_drive_measured_object_linear_velocity_m_s",
            "issued_drive_measured_object_pose",
            "issued_drive_measured_qpos",
            "issued_drive_measured_qvel",
            "issued_drive_modes",
            "issued_drive_schema_version",
            "issued_drive_source_row",
            "issued_drive_stiffness",
            "issued_drive_substep_in_frame",
            "issued_drive_support_names",
            "issued_drive_targets",
            "issued_drive_velocity_targets",
            "loaded_pair_sha256",
            "physics_substeps",
            "physics_timestep_s",
            "q_actual",
            "source_frames",
        )}

    source_frames = np.asarray(trace["source_frames"], int)
    row_index = {}
    for frame in range(110, 136):
        hits = np.flatnonzero(source_frames == frame)
        if len(hits) != 1:
            raise ValueError(f"expected one baseline control row for source frame {frame}")
        row_index[frame] = int(hits[0])
    first, contact, last = 110, 125, 135
    first_idx, last_idx = row_index[first], row_index[last]
    drive_rows = np.asarray(trace["issued_drive_source_row"], int)
    keep = (drive_rows >= first_idx) & (drive_rows <= last_idx)
    old_commands = np.asarray(trace["issued_drive_targets"])[keep].copy()
    commands = old_commands.copy()
    command_rows = drive_rows[keep]
    dt = float(trace["physics_timestep_s"])

    names = trace["issued_drive_joint_names"].astype(str).tolist()
    left_arm = [names.index(f"left_arm_joint{i}") for i in range(1, 7)]
    left_fingers = [names.index(f"left_gripper_finger_joint{i}") for i in (1, 2)]
    right_fingers = [names.index(f"right_gripper_finger_joint{i}") for i in (1, 2)]
    locked = [i for i in range(len(names)) if i not in set(left_arm + left_fingers)]

    scene, robot = r1._build_scene(planar_base=True)
    robot.set_root_pose(r1.sapien.Pose())
    joints = robot.get_active_joints()
    limits = np.asarray([joints[i].get_limits()[0] for i in left_arm], float)
    previous = np.asarray(trace["q_actual"][first_idx, left_arm], float).copy()
    max_step = np.deg2rad(18.)
    solutions = {}
    audit_rows = []

    for frame in range(first, last + 1):
        idx = row_index[frame]
        q_state = np.asarray(trace["q_actual"][idx], float).copy()
        q_state[left_arm] = previous
        robot.set_qpos(q_state)
        object_pose = np.asarray(trace["actual_object"][idx], float)
        observed_pad = np.asarray(trace["actual_pad_left"][idx], float)
        local = np.linalg.solve(object_pose, observed_pad)
        amount = np.clip((frame - first) / (contact - first), 0., 1.)
        amount = amount * amount * (3. - 2. * amount)
        local[:3, 3] = (1. - amount) * local[:3, 3] + amount * np.array([0., 0., -.027])
        goal = object_pose @ local
        lo = np.maximum(limits[:, 0], previous - max_step)
        hi = np.minimum(limits[:, 1], previous + max_step)
        solved = r1.bp.limit_aware_resolve(
            robot, "left", left_arm, previous, lo, hi, w_pos=42., w_ori=4.,
            target=(goal[:3, 3], goal[:3, :3]), seed=previous,
            posture_reference=previous, posture_weight=.05)
        fk_p, fk_R = r1.bp._gripper_pad_fk(robot, "left", left_arm, solved)
        pos_error = float(np.linalg.norm(fk_p - goal[:3, 3]))
        angle_error = float(np.degrees(Rotation.from_matrix(goal[:3, :3].T @ fk_R).magnitude()))
        previous = np.asarray(solved, float).copy()
        solutions[idx] = previous.copy()
        support_top = float(json.loads((package / "geometry.json").read_text())["supports"]["pickup"]["center"][2])
        support_gap = float(object_pose[2, 3] - .0425 - support_top)
        audit_rows.append([frame, float(np.linalg.norm(local[:2, 3])*1000), local[2, 3]*1000,
                           pos_error*1000, angle_error, np.degrees(np.max(np.abs(previous -
                           np.asarray(trace["q_actual"][idx, left_arm])))), support_gap*1000])

    for k, old_row in enumerate(command_rows):
        frame_index = int(old_row)
        if frame_index in solutions:
            commands[k, left_arm] = solutions[frame_index]
        if frame_index >= row_index[120]:
            commands[k, left_fingers] = commands[k, right_fingers]

    if not np.array_equal(commands[:, locked], old_commands[:, locked]):
        raise AssertionError("base, torso, right arm, or right fingers changed")
    if float(np.min(np.asarray(audit_rows)[:, -1])) <= 50.:
        raise AssertionError("snapshot contact window lacks 50 mm object-to-support clearance")

    previous_step = int(np.flatnonzero(drive_rows == first_idx)[0]) - 1
    if previous_step < 0:
        raise ValueError("missing measured state before snapshot start")
    src_indices = drive_rows[keep] - first_idx
    substep = np.asarray(trace["issued_drive_substep_in_frame"], int)[keep]
    physics_substeps = np.asarray(trace["physics_substeps"], int)[first_idx:last_idx + 1]
    finger_names = np.array([
        "right_gripper_finger_link1", "right_gripper_finger_link2",
        "left_gripper_finger_link1", "left_gripper_finger_link2"], dtype="U64")
    snapshot = {
        "loaded_pair_sha256": trace["loaded_pair_sha256"],
        "issued_drive_schema_version": trace["issued_drive_schema_version"],
        "issued_drive_joint_names": trace["issued_drive_joint_names"],
        "issued_drive_modes": trace["issued_drive_modes"],
        "issued_drive_targets": commands,
        "issued_drive_velocity_targets": np.asarray(trace["issued_drive_velocity_targets"])[keep].copy(),
        "issued_drive_stiffness": np.asarray(trace["issued_drive_stiffness"])[keep].copy(),
        "issued_drive_damping": np.asarray(trace["issued_drive_damping"])[keep].copy(),
        "issued_drive_force_limit": np.asarray(trace["issued_drive_force_limit"])[keep].copy(),
        "issued_drive_source_row": src_indices.astype(np.int32),
        "issued_drive_substep_in_frame": substep.astype(np.int32),
        "issued_drive_time_s": np.arange(len(commands), dtype=float) * dt,
        "issued_drive_support_names": trace["issued_drive_support_names"],
        "issued_drive_finger_names": finger_names,
        "issued_drive_geometry_sha256": trace["issued_drive_geometry_sha256"],
        "physics_substeps": physics_substeps,
        "initial_robot_qpos": trace["issued_drive_measured_qpos"][previous_step].astype(np.float32),
        "initial_robot_qvel": trace["issued_drive_measured_qvel"][previous_step].astype(np.float32),
        "initial_robot_joint_names": trace["issued_drive_joint_names"],
        "initial_object_pose": trace["issued_drive_measured_object_pose"][previous_step].astype(np.float32),
        "initial_object_linear_velocity_m_s": trace["issued_drive_measured_object_linear_velocity_m_s"][previous_step].astype(np.float32),
        "initial_object_angular_velocity_rad_s": trace["issued_drive_measured_object_angular_velocity_rad_s"][previous_step].astype(np.float32),
        "physics_timestep_s": np.asarray(dt, dtype=float),
    }
    np.savez_compressed(target_path, **snapshot)
    with audit_path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["source_frame", "goal_radius_mm", "goal_z_mm", "left_fk_position_error_mm",
                         "left_fk_orientation_error_deg", "left_joint_delta_from_measured_deg",
                         "object_support_clearance_mm"])
        writer.writerows(audit_rows)
    policy = {
        "kind": "measured_state_left_contact_probe",
        "baseline_trace": str(source.relative_to(ROOT)),
        "baseline_trace_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_package": str(package.relative_to(ROOT)),
        "loaded_pair_sha256": str(trace["loaded_pair_sha256"].item()),
        "snapshot_source_frames": [first, last],
        "contact_target_frame": contact,
        "target": "left pad tracks measured baseline actor pose; its object-frame center eases to [0,0,-0.027] m by frame 125",
        "left_orientation": "preserved from the baseline measured left pad relative to the actual object",
        "fixed_variables": ["base drives", "torso drives", "right arm drives", "right finger drives"],
        "changed_variables": ["left arm joint targets", "left finger targets from frame 120 onward"],
        "physics_replay": "pipeline/agent6/test/checks/replay_issued_drive.py with four named fingers",
        "claim_scope": "same-object touch only; not evidence of bimanual carrying"
    }
    (out / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    print(json.dumps({"snapshot_trace": str(target_path), "rows": len(physics_substeps),
                      "substeps": len(commands), "pair_sha256": policy["loaded_pair_sha256"],
                      "left_fk_error_p95_mm": float(np.percentile(np.asarray(audit_rows)[:, 3], 95)),
                      "left_fk_error_max_mm": float(np.max(np.asarray(audit_rows)[:, 3])),
                      "support_clearance_min_mm": float(np.min(np.asarray(audit_rows)[:, -1])),
                      "right_base_torso_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
