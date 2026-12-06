"""Replay the actual trial lift and hold the last issued targets for one second."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.agent3.test.checks.audit_carry_pickup import measured_pad_fk


def run(package, physics, config, interpreter, output):
    source = physics / "multicontact_trace.npz"
    clearance = json.loads(config.read_text())["physics_gates"]["lift_clearance_mm"]
    output.mkdir()
    with np.load(source, allow_pickle=False) as t:
        lift_start = int(np.flatnonzero(t["live_carry_anchor_rows"])[0])
        anchor_row = lift_start - 1
        dt = float(t["physics_timestep_s"])
        count = round(1. / dt)
        prefix = int(t["physics_substeps"][:lift_start].sum())
        if t["object_clearance_mm"][anchor_row] < clearance or not t["bilateral"][anchor_row]:
            raise ValueError("No measured bilateral clearance at the selected pickup")
        arrays = {key: t[key] for key in t if key.startswith("initial_") or key in (
            "issued_drive_schema_version", "issued_drive_joint_names", "issued_drive_modes",
            "issued_drive_geometry_sha256", "issued_drive_support_names", "issued_drive_finger_names",
            "loaded_pair_sha256", "physics_timestep_s")}
        arrays["physics_substeps"] = np.r_[t["physics_substeps"][:lift_start], count]
        for key in ("targets", "velocity_targets", "stiffness", "damping", "force_limit"):
            old = t[f"issued_drive_{key}"].reshape(len(t["issued_drive_time_s"]), -1)
            tail = np.repeat(old[prefix-1:prefix], count, axis=0)
            if key == "velocity_targets":
                tail[:] = 0
            arrays[f"issued_drive_{key}"] = np.concatenate((old[:prefix], tail))
        arrays["issued_drive_source_row"] = np.r_[t["issued_drive_source_row"][:prefix], np.repeat(lift_start, count)]
        arrays["issued_drive_substep_in_frame"] = np.r_[t["issued_drive_substep_in_frame"][:prefix], np.arange(count)]
        arrays["issued_drive_time_s"] = np.arange(prefix + count)*dt
        baseline = t["issued_drive_measured_qpos"][:prefix]
        baseline_object = t["issued_drive_measured_object_pose"][:prefix]
        source_frame = int(t["source_frames"][anchor_row])
    np.savez_compressed(output / "hold-drive.npz", **arrays)
    subprocess.run([interpreter, "pipeline/agent6/test/checks/replay_issued_drive.py",
                    str(package), str(output / "hold-drive.npz"), str(output / "physics")], check=True)
    with np.load(output / "physics/issued_drive_replay.npz", allow_pickle=False) as replay:
        np.testing.assert_array_equal(replay["qpos"][:prefix], baseline)
        np.testing.assert_array_equal(replay["object_pose"][:prefix], baseline_object)
        sel = slice(prefix - 1, None)
        q = replay["qpos"][sel]
        names = list(replay["joint_names"])
        t = np.linalg.solve(replay["object_pose"][sel], measured_pad_fk(q, names))
        delta = np.linalg.solve(t[0], t)
        slip = np.linalg.norm(delta[:, :3, 3], axis=1)*1000
        rotation = np.degrees(Rotation.from_matrix(delta[:, :3, :3]).magnitude())
        bilateral = replay["bilateral_contact"][sel]
    with (output / "hold.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["time_from_lift_s", "slip_mm", "slip_deg", "bilateral"])
        writer.writerows(zip(np.arange(len(slip))*dt, slip, rotation, bilateral))
    summary = dict(trace_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   anchor_source_frame=source_frame, replay_prefix_steps=prefix,
                   hold_steps=count, bilateral_hold_steps=int(bilateral[1:].sum()),
                   peak_slip_mm=float(slip.max()), final_slip_mm=float(slip[-1]),
                   peak_slip_deg=float(rotation.max()), final_slip_deg=float(rotation[-1]),
                   measured_base_span_mm=float(np.linalg.norm(np.ptp(q[:, :2], axis=0))*1000))
    (output / "hold.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "physics", "config", "interpreter", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.package, args.physics, args.config, str(args.interpreter), args.output)
