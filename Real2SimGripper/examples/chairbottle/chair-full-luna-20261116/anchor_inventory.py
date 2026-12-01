import json
from pathlib import Path
import numpy as np
import trimesh
root = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
base = root / "examples/chairbottle/stage5-contact-luna-high-20261112"
low = base / "chair-r1-v5/low-crouch"
out = root / "examples/chairbottle/chair-full-luna-20261116"
candidates = json.loads((low / "independent_native_fk_candidates.json").read_text())
summary = []
for c in candidates.get("candidates", []):
    summary.append({k:c.get(k) for k in (
        "candidate_id", "support", "support_name", "actual_pad_position_m",
        "actual_pad_rotation_matrix", "object_center_m", "base_se2_world",
        "torso_absolute_deg", "contact_residual_mm", "normal",
    ) if k in c})
targets = np.load(low / "wood_white_contact_anchored_376f_paircorr3.npz")
frame_ids = [0, 1, 6, 10, 12, 13, 16, 24, 36, 42, 80, 150, 156, 168,
             192, 198, 216, 222, 228, 276, 300, 360, 450, 498, 510,
             567, 569, 570, 576, 588, 591]
target_rows = []
for f in frame_ids:
    if f not in targets["src_frames"]:
        continue
    i = int(np.flatnonzero(targets["src_frames"] == f)[0])
    obj = targets["T_world_object"][i]
    pad = targets["T_world_pad"][i]
    target_rows.append({
        "frame": f, "grip_state": int(targets["grip_states"][i]),
        "grip": targets["grip"][i].tolist(),
        "object_xyz_m": obj[:3, 3].tolist(), "pad_xyz_m": pad[:3, 3].tolist(),
        "base_reference_se2": targets["base_reference_se2"][i].tolist(),
    })
snapshot_rows = []
for f in (0, 12, 198, 588):
    p = base / f"shared-static-v5-gravity/final_scene_stage5_shared_F{f:03d}.glb"
    scene = trimesh.load(p, force="scene", process=False)
    matches = [n for n in scene.graph.nodes_geometry if "bottle" in n.lower()]
    snapshot_rows.append({"source_frame": f, "nodes": matches,
                          "transforms": {n: scene.graph[n][0].tolist() for n in matches}})
report = {
    "candidate_ids": [c.get("candidate_id") for c in candidates.get("candidates", [])],
    "candidates": summary,
    "target_sample_rows": target_rows,
    "v5_snapshot_bottle_nodes": snapshot_rows,
    "wood_collider_validation": json.loads((base / "seat-collision-repair/projection-v5/validation.json").read_text()),
    "white_collider_validation": json.loads((base / "chair-gravity-physics/run-v5-corrected/summary.json").read_text()),
}
(out / "anchor_inventory.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k:report[k] for k in ("candidate_ids", "candidates", "target_sample_rows", "v5_snapshot_bottle_nodes")}, indent=2))