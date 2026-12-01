"""Inspect RAS chairbottle GLB geometry in world coordinates."""
import json
from pathlib import Path

import numpy as np
import trimesh

out = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/ras-r1.rdYfGP/ras")
scene = trimesh.load(out / "final_scene.glb", force='scene', process=False)
cal = json.loads((out / "coordinate_alignment.json").read_text())
R = np.asarray(cal['R'])
t = np.asarray(cal['t'])
print("alignment stage:", cal.get('stage') or cal.get('alignment_stage') or list(cal.keys()))
for node in scene.graph.nodes_geometry:
    pose, geom_name = scene.graph[node]
    mesh = scene.geometry[geom_name]
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0:
        continue
    v = (pose[:3, :3] @ mesh.vertices.T).T + pose[:3, 3]
    vw = v @ R.T + t
    print(f"{node}: glb_bounds_lo={np.round(v.min(0), 3)} hi={np.round(v.max(0), 3)}")
    print(f"          room_bounds_lo={np.round(vw.min(0), 3)} hi={np.round(vw.max(0), 3)}")
