#!/usr/bin/env python3
"""Validate a public R1 per-substep issued-drive trace without loading pickle data."""
import argparse
import json
from pathlib import Path
import numpy as np

REQUIRED = (
    "loaded_pair_sha256", "issued_drive_schema_version", "issued_drive_joint_names",
    "issued_drive_targets", "issued_drive_velocity_targets", "issued_drive_stiffness",
    "issued_drive_damping", "issued_drive_force_limit", "issued_drive_source_row",
    "issued_drive_substep_in_frame", "issued_drive_time_s", "initial_robot_qpos",
    "initial_robot_qvel", "initial_robot_joint_names", "initial_object_pose",
    "initial_object_linear_velocity_m_s", "initial_object_angular_velocity_rad_s",
    "physics_timestep_s", "physics_substeps",
)


def validate(path):
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in REQUIRED if key not in archive.files]
        if missing:
            raise ValueError("missing capture fields: " + ", ".join(missing))
        data = {key: archive[key].copy() for key in REQUIRED}
        data["geometry_sha256_present"] = "issued_drive_geometry_sha256" in archive.files
        data["measured_substeps_present"] = "issued_drive_measured_qpos" in archive.files
        if data["geometry_sha256_present"]:
            data["geometry_sha256"] = str(archive["issued_drive_geometry_sha256"].item())
    if int(data["issued_drive_schema_version"]) != 1:
        raise ValueError("unsupported capture schema version")
    commands = data["issued_drive_targets"]
    velocities = data["issued_drive_velocity_targets"]
    if commands.ndim == 3 and commands.shape[-1] == 1:
        commands = commands[..., 0]
    if velocities.ndim == 3 and velocities.shape[-1] == 1:
        velocities = velocities[..., 0]
    if commands.ndim != 2 or velocities.shape != commands.shape:
        raise ValueError("drive command arrays must be [substeps, joints]")
    count, dof = commands.shape
    names = data["issued_drive_joint_names"].astype(str)
    initial_names = data["initial_robot_joint_names"].astype(str)
    if names.shape != (dof,) or initial_names.tolist() != names.tolist():
        raise ValueError("joint names do not match command columns or initial state")
    if data["initial_robot_qpos"].shape != (dof,) or data["initial_robot_qvel"].shape != (dof,):
        raise ValueError("initial qpos/qvel do not match joint count")
    for key in ("issued_drive_stiffness", "issued_drive_damping", "issued_drive_force_limit"):
        if data[key].shape != (count, dof):
            raise ValueError(f"{key} dimensions mismatch")
    row = data["issued_drive_source_row"].astype(int)
    sub = data["issued_drive_substep_in_frame"].astype(int)
    steps = data["physics_substeps"].astype(int)
    if row.shape != (count,) or sub.shape != (count,) or count != int(steps.sum()):
        raise ValueError("capture length differs from public physics clock")
    expected_row = np.repeat(np.arange(len(steps)), steps)
    expected_sub = np.concatenate([np.arange(int(n)) for n in steps])
    if not np.array_equal(row, expected_row) or not np.array_equal(sub, expected_sub):
        raise ValueError("source-row/substep map does not follow the executed clock")
    dt = float(data["physics_timestep_s"])
    times = data["issued_drive_time_s"]
    if not np.isfinite(dt) or dt <= 0 or times.shape != (count,):
        raise ValueError("invalid physics timestep/timestamp dimensions")
    if not np.allclose(times, np.arange(count) * dt, atol=1e-12, rtol=0):
        raise ValueError("issued-drive timestamps are not a fixed-step clock")
    if not np.isfinite(commands).all() or not np.isfinite(velocities).all():
        raise ValueError("drive targets contain non-finite values")
    for key in ("issued_drive_measured_qpos", "issued_drive_measured_qvel",
                "issued_drive_measured_object_pose", "issued_drive_support_impulse_ns",
                "issued_drive_finger_impulse_ns"):
        with np.load(path, allow_pickle=False) as archive:
            if key in archive.files and archive[key].shape[0] != count:
                raise ValueError(f"{key} does not cover every captured substep")
    return {
        "capture_pass": True,
        "schema_version": 1,
        "pair_sha256": str(data["loaded_pair_sha256"].item()),
        "geometry_sha256_present_in_trace": data["geometry_sha256_present"],
        "geometry_sha256": data.get("geometry_sha256"),
        "substeps": count,
        "source_rows": len(steps),
        "joint_count": dof,
        "dt_s": dt,
        "initial_qpos_qvel_present": True,
        "per_substep_measurements_present": data["measured_substeps_present"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate(args.trace)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
