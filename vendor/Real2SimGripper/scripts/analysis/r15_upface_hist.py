# -*- coding: utf-8 -*-
"""Histogram up-facing triangle center z for chair support meshes (R15)."""
from pathlib import Path
import numpy as np
import trimesh

PAIR = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review/round6/chairbottle/stage1-r2/pair")
FILES = {
    "table.obj": PAIR / "scene_assets/table.obj",
    "chair.obj": PAIR / "scene_assets/chair.obj",
    "desk.obj": PAIR / "scene_assets/desk.obj",
}
for name, p in FILES.items():
    m = trimesh.load(str(p), force="mesh", process=False)
    up = m.face_normals[:, 2] >= 0.95
    tc = m.triangles_center[up, 2]
    print(f"== {name} upface tris={int(up.sum())}")
    # 25mm bins
    edges = np.arange(0.0, 0.46, 0.025)
    hist, _ = np.histogram(tc, bins=edges)
    for lo, hi, c in zip(edges[:-1], edges[1:], hist):
        if c:
            sub = tc[(tc >= lo) & (tc < hi)]
            print(f"  z[{lo:.3f},{hi:.3f}): n={c}  min={sub.min():.4f} max={sub.max():.4f}")
