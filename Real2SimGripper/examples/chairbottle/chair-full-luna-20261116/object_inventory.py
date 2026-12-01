from pathlib import Path
import numpy as np
import trimesh
root = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
base = root / "examples/chairbottle/stage5-contact-luna-high-20261112"
for version in ("shared-static-v5-gravity", "corrected-candidates"):
    print("VERSION", version)
    for f in (0,12,198,588):
        p = base / f"{version}/final_scene_stage5_shared_F{f:03d}.glb" if version == "shared-static-v5-gravity" else base / f"{version}/candidate_stage5_F{f:03d}.glb"
        if not p.is_file():
            continue
        scene = trimesh.load(p, force="scene", process=False)
        for node in scene.graph.nodes_geometry:
            if "bottle" not in node.lower():
                continue
            pose, geom = scene.graph[node]
            mesh = scene.geometry[geom].copy()
            mesh.apply_transform(pose)
            print(f, node, geom, "pose_xyz",pose[:3,3].tolist(), "bounds",mesh.bounds.tolist(), "center",mesh.bounds.mean(0).tolist(), "extent",mesh.extents.tolist())
for name in ("pkg-north-gated-retry",):
    p = root / f"examples/chairbottle/stage5-contact-luna-high-20261112/r1-same-table-smoke/{name}/paired_targets.npz"
    if p.is_file():
        d=np.load(p)
        for f in (0,12,24,36,42,76,124):
            i=f
            print("TABLE_SMOKE",f, "obj",d["T_world_object"][i,:3,3].tolist(), "pad",d["T_world_pad"][i,:3,3].tolist(), "grip",d["grip"][i].tolist(), "state",int(d["grip_states"][i]))