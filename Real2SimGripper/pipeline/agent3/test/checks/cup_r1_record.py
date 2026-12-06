#!/usr/bin/env python3
"""Export phase-aligned R1 measurements and an identity receipt for a cup run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()
    package, run, fixture = (path.resolve() for path in (args.package, args.run, args.fixture))
    raw_path = run / "physics" / "multicontact_trace.npz"
    verdict_path = run / "physics" / "verdict.json"
    pair_path = package / "paired_targets.npz"
    manifest_path = package / "agile_pair_manifest.json"
    seed_path = package / "execution_seed.npz"
    if not all(path.is_file() for path in (raw_path, verdict_path, pair_path, manifest_path, seed_path)):
        raise FileNotFoundError("R1 physics outputs or package inputs are incomplete")

    manifest = json.loads(manifest_path.read_text())
    verdict = json.loads(verdict_path.read_text())
    with np.load(pair_path, allow_pickle=False) as pair:
        pair_frames = np.asarray(pair["src_frames"])
        phase = np.asarray(pair["phase"]).astype(str)
        phase_ids = np.asarray(pair["phase_id"], dtype=np.int16)
        target_support = np.asarray(pair["support_ids"]).astype(str)
        expected_pair_hash = str(pair["pair_sha256"].item()) if "pair_sha256" in pair else sha256(pair_path)
        expected_yaw_delta = float(pair["base_reference_se2"][-1, 2] - pair["base_reference_se2"][0, 2])
    if expected_pair_hash != sha256(pair_path) or manifest["pair_sha256"] != expected_pair_hash:
        raise ValueError("package pair hash does not match its manifest")
    with np.load(seed_path, allow_pickle=False) as seed:
        jaw_indices = np.asarray(seed["jaw_joint_indices"], dtype=int)
        arm_indices = np.asarray(seed["arm_joint_indices"], dtype=int)
        joint_names = np.asarray(seed["active_joint_names"]).astype(str)
    with np.load(raw_path, allow_pickle=False) as trace:
        loaded_pair_hash = str(trace["loaded_pair_sha256"].item())
        source_time = np.asarray(trace["source_time_frames"], dtype=float)
        row = np.clip(np.searchsorted(pair_frames, source_time, side="right") - 1, 0, len(pair_frames)-1)
        names = np.asarray(trace["support_names"]).astype(str)
        impulse = np.asarray(trace["support_impulse_by_name"], dtype=float).T
        steps = np.asarray(trace["physics_substeps"], dtype=float)
        support_force = np.divide(impulse * 250., steps[:, None],
                                  out=np.zeros_like(impulse), where=steps[:, None] > 0)
        actual_obj = np.asarray(trace["actual_object"], dtype=float)
        actual_base = np.asarray(trace["base_world_se2"], dtype=float)
        auth = np.asarray(trace["authorized_release"], dtype=bool)
        measured_opening = np.asarray(trace["measured_opening"], dtype=bool)
        bilateral_steps = np.asarray(trace["bilateral_substeps"], dtype=int)
        forces = np.asarray(trace["grasp_normal_force_n"], dtype=float)
        q_actual = np.asarray(trace["q_actual"], dtype=float)
        arm_command = np.asarray(trace["arm_joint_targets"], dtype=float)
        jaw_actual = q_actual[:, jaw_indices]
        safe = {
            "source_frames": np.asarray(trace["source_frames"]),
            "source_time_frames": source_time,
            "physics_substeps": steps.astype(np.int32),
            "sim_time_s": np.asarray(trace["sim_time_s"], dtype=float),
            "phase_id": phase_ids[row],
            "phase_label": phase[row],
            "source_support_id": target_support[row],
            "commanded_q": arm_command,
            "commanded_q_joint_names": joint_names[arm_indices],
            "measured_q": q_actual,
            "measured_q_joint_names": joint_names,
            "measured_jaw_positions_m": jaw_actual,
            "measured_jaw_joint_names": joint_names[jaw_indices],
            "executed_jaw_targets_m": np.asarray(trace["executed_grip"], dtype=float),
            "per_finger_contact_force_n": forces,
            "support_names": names,
            "support_contact_impulse_ns": impulse,
            "support_contact_force_n": support_force,
            "actual_cup_pose": actual_obj,
            "actual_base_world_se2": actual_base,
            "commanded_base_world_se2": np.asarray(trace["base_world_se2_target"], dtype=float),
            "actual_pad_pose": np.asarray(trace["actual_pad"], dtype=float),
            "bilateral_contact_substeps": bilateral_steps,
            "authorized_release": auth,
            "measured_opening": measured_opening,
            "loaded_pair_sha256": np.asarray(loaded_pair_hash),
        }
    if loaded_pair_hash != expected_pair_hash:
        raise ValueError(f"R1 loaded {loaded_pair_hash}, expected {expected_pair_hash}")
    enriched_path = run / "physics" / "trace.npz"
    np.savez_compressed(enriched_path, **safe)

    hard = verdict.get("hard_gates", {})
    z = actual_obj[:, 2, 3]
    lift_rows = np.flatnonzero(z >= z[0] + .05)
    bilateral_rows = np.flatnonzero(bilateral_steps > 0)
    auth_rows = np.flatnonzero(auth)
    opening_rows = np.flatnonzero(measured_opening)
    support_max = {str(name): float(support_force[:, i].max()) for i, name in enumerate(names)}
    phase_counts = {name: int(np.sum((phase[row] == name) & (bilateral_steps > 0)))
                    for name in dict.fromkeys(phase.tolist())}
    summary = {
        "run": str(run),
        "package": str(package),
        "package_pair_sha256": expected_pair_hash,
        "loaded_pair_sha256": loaded_pair_hash,
        "raw_trace_sha256": sha256(raw_path),
        "enriched_trace_sha256": sha256(enriched_path),
        "rows": int(len(source_time)),
        "phase_labels": list(dict.fromkeys(phase.tolist())),
        "bilateral_contact_frames": int(hard.get("bilateral_hold_confirmation_frames", len(bilateral_rows))),
        "first_bilateral_frame": int(np.asarray(safe["source_frames"])[bilateral_rows[0]]) if len(bilateral_rows) else None,
        "phase_bilateral_frames": phase_counts,
        "peak_finger_normal_force_n": forces.max(axis=0).tolist(),
        "lift_confirmed_by_r1": bool(hard.get("lift_confirmed", False)),
        "first_50mm_cup_lift_frame": int(np.asarray(safe["source_frames"])[lift_rows[0]]) if len(lift_rows) else None,
        "maximum_cup_center_z_m": float(z.max()),
        "final_cup_pose": actual_obj[-1].tolist(),
        "actual_base_yaw_delta_rad": float(actual_base[-1, 2] - actual_base[0, 2]),
        "expected_base_yaw_delta_rad": expected_yaw_delta,
        "base_yaw_target_error_end_deg": float(np.degrees(np.arctan2(
            np.sin(actual_base[-1, 2] - safe["commanded_base_world_se2"][-1, 2]),
            np.cos(actual_base[-1, 2] - safe["commanded_base_world_se2"][-1, 2])))),
        "support_peak_force_n": support_max,
        "release_authorization_frames": np.asarray(safe["source_frames"])[auth_rows].astype(int).tolist(),
        "measured_opening_frames": np.asarray(safe["source_frames"])[opening_rows].astype(int).tolist(),
        "release_events": int(hard.get("release_events", verdict.get("release_events", 0))),
        "settle_rest_verified": int(hard.get("settle_rest_verified", 0)),
        "joint_limits_ok": bool(hard.get("joint_limits_ok", False)),
        "torso_pitch_within_hard_limits": bool(hard.get("torso_pitch_within_hard_limits", False)),
        "physics_success": bool(hard.get("lift_confirmed", False)
                                and hard.get("release_events", 0) > 0
                                and len(opening_rows) > 0),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    package_hashes = {path.relative_to(package).as_posix(): sha256(path)
                      for path in sorted(package.rglob("*")) if path.is_file()}
    receipt = {
        "run_dir": str(run),
        "package_dir": str(package),
        "package_hashes": package_hashes,
        "fixture_hand_target_sha256": sha256(fixture / "hand_targets.npz"),
        "fixture_geometry_sha256": sha256(fixture / "geometry.json"),
        "source_video_sha256": None,
        "source_video_kind": "synthetic fixture trajectory",
        "loaded_pair_sha256": loaded_pair_hash,
        "raw_trace_sha256": sha256(raw_path),
        "trace_sha256": sha256(enriched_path),
        "seed_sha256": sha256(seed_path),
        "run_command": args.command,
        "summary": summary,
    }
    (run / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
