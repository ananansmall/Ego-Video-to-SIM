# -*- coding: utf-8 -*-
"""Measure OBJ mesh bounds & face normals for Chairbottle pair assets (R15 scene review)."""
from pathlib import Path
import numpy as np
import trimesh

PAIR = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review/round6/chairbottle/stage1-r2/pair")
FILES = {
    "desk.obj": PAIR / "scene_assets/desk.obj",
    "table.obj": PAIR / "scene_assets/table.obj",
    "chair.obj": PAIR / "scene_assets/chair.obj",
    "case_collision.obj": PAIR / "case_collision.obj",
    "case_metric.obj": PAIR / "case_metric.obj",
}
for name, p in FILES.items():
    m = trimesh.load(str(p), force="mesh", process=False)
    print(f"== {name}")
    print("  vertices", len(m.vertices), "faces", len(m.faces))
    print("  bounds min", m.bounds[0].round(5), "max", m.bounds[1].round(5))
    print("  size", (m.bounds[1] - m.bounds[0]).round(5))
    up = (m.face_normals[:, 2] >= 0.95)
    if up.any():
        print("  upface count", int(up.sum()))
        tc = m.triangles_center[up]
        print("  upface triangle z range", float(tc[:, 2].min()), float(tc[:, 2].max()))
        # topmost upface triangles within 3cm of the max
        top = up & (np.abs(m.triangles_center[:, 2] - m.triangles_center[up, 2].max()) < 0.03)
        print("  top-band upface tris", int(top.sum()), "centers z", np.unique(np.round(m.triangles_center[top, 2], 4)))
    else:
        print("  NO up-facing faces (normal z>=0.95)")
