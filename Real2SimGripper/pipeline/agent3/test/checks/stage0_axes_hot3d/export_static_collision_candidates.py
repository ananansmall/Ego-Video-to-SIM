#!/usr/bin/env python3
"""Export passing static HOT3D candidates as one-row poses for collision audit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("repo", type=Path)
ap.add_argument("diagnostic", type=Path)
ap.add_argument("candidate_poses", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--frames", type=int, nargs="+", default=[12, 110])
args = ap.parse_args()
repo = args.repo.resolve()
diagnostic_path = args.diagnostic.resolve()
poses_path = args.candidate_poses.resolve()
out = args.out.resolve()
candidate_dir = out / "collision_candidates"
audit_dir = out / "collision_audit"
candidate_dir.mkdir(parents=True, exist_ok=True)
audit_dir.mkdir(parents=True, exist_ok=True)

diag = json.loads(diagnostic_path.read_text())
poses = np.load(poses_path, allow_pickle=False)
names = [str(name) for name in poses["joint_names"].tolist()]
name_to_index = {name: i for i, name in enumerate(names)}
selected_names = (
    [f"right_arm_joint{i}" for i in range(1, 7)]
    + [f"torso_joint{i}" for i in range(1, 5)]
    + [f"left_arm_joint{i}" for i in range(1, 7)]
)
selected_indices = np.asarray([name_to_index[name] for name in selected_names], dtype=int)
frame_rows = {int(frame): i for i, frame in enumerate(poses["frames"].tolist())}

def portable_path(path):
    try:
        return path.relative_to(repo).as_posix()
    except ValueError:
        return str(path)

mapping = {
    "source_pose_provenance": (
        "candidate_poses.npz q is the recorded command plan; the Stage0 source trace has no "
        "robot joint-state telemetry"
    ),
    "candidate_pose_sha256": hashlib.sha256(poses_path.read_bytes()).hexdigest(),
    "static_diagnostic_sha256": hashlib.sha256(diagnostic_path.read_bytes()).hexdigest(),
    "q_selected_order": selected_names,
    "replacement_rule": "copy candidate_poses.q at the source frame, then replace the 16 selected arm/torso joints with q_selected_rad",
    "audit_method": "one candidate per NPZ; frames[] retains the original source frame id",
    "candidates": [],
}
for frame in args.frames:
    row = frame_rows[frame]
    static = diag["results"][str(frame)]["same_station_static_seed_sweep"]
    for result in static:
        if not result["common_evaluation"]["combined_pass"]:
            continue
        seed = int(result["random_seed"])
        candidate_id = f"F{frame:03d}_seed{seed}"
        qfull = np.asarray(poses["q"][row], dtype=float).copy()
        qsel = np.asarray(result["q_selected_rad"], dtype=float)
        if qsel.shape != (len(selected_indices),):
            raise ValueError(f"{candidate_id}: expected {len(selected_indices)} selected joints, got {qsel.shape}")
        qfull[selected_indices] = qsel
        base = np.asarray(result["base_xyz_yaw"], dtype=float)
        input_path = candidate_dir / f"{candidate_id}.npz"
        audit_path = audit_dir / candidate_id
        np.savez_compressed(
            input_path,
            frames=np.asarray([frame], dtype=np.int64),
            q=qfull[None, :],
            base=base[None, :],
            joint_names=np.asarray(names),
            candidate_id=np.asarray([candidate_id]),
            seed_id=np.asarray([seed], dtype=np.int64),
            seed_source=np.asarray([result["initial_seed_source"]]),
            q_selected_rad=qsel[None, :],
            q_selected_joint_names=np.asarray(selected_names),
        )
        mapping["candidates"].append({
            "candidate_id": candidate_id,
            "source_frame": frame,
            "random_seed": seed,
            "initial_seed_source": result["initial_seed_source"],
            "combined_gate_pass": result["common_evaluation"]["combined_pass"],
            "base_xyz_yaw": base.tolist(),
            "candidate_npz": portable_path(input_path),
            "candidate_npz_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "audit_output_dir": portable_path(audit_path),
            "candidate_q_sha256": hashlib.sha256(qfull.tobytes()).hexdigest(),
            "q_selected_joint_names": selected_names,
            "q_selected_rad": qsel.tolist(),
            "joint_margins_deg": {
                side: result[f"{side}_min_URDF_margin_deg"]
                for side in ("right", "torso", "left")
            },
        })
mapping_path = out / "collision_candidate_map.json"
mapping_path.write_text(json.dumps(mapping, indent=2) + "\n")
print(json.dumps({"candidate_count": len(mapping["candidates"]), "mapping": str(mapping_path)}, indent=2))
