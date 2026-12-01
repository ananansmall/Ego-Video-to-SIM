# -*- coding: utf-8 -*-
"""Raycast support meshes at the object's place XY to find seat top z + normal (R15).
Uses an explicit triangle loop, no rtree dependency."""
from pathlib import Path
import numpy as np
import trimesh

PAIR = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review/round6/chairbottle/stage1-r2/pair")

PLACES = {
    "desk_table": (1.5015549659729004, 0.1650, 0.4923),
    "wooden_chair": (0.8376, 0.7315, 0.3003),
    "white_plastic_chair": (0.4015, -0.3344, 0.2934),
}
MESH = {
    "desk_table": PAIR / "scene_assets/desk.obj",
    "wooden_chair": PAIR / "scene_assets/table.obj",
    "white_plastic_chair": PAIR / "scene_assets/chair.obj",
}


def ray_tri_z(p0, d, tri):
    """Moller-Trumbore; return t if within, else None."""
    v0, v1, v2 = tri
    e1 = v1 - v0
    e2 = v2 - v0
    pv = np.cross(d, e2)
    det = np.dot(e1, pv)
    if abs(det) < 1e-12:
        return None
    inv = 1.0 / det
    tv = p0 - v0
    u = np.dot(tv, pv) * inv
    if not (0.0 <= u <= 1.0):
        return None
    qv = np.cross(tv, e1)
    v = np.dot(d, qv) * inv
    if v < 0.0 or u + v > 1.0:
        return None
    t = np.dot(e2, qv) * inv
    if t <= 0.0:
        return None
    return t


for name, (x, y, oz) in PLACES.items():
    m = trimesh.load(str(MESH[name]), force="mesh", process=False)
    origin = np.array([x, y, 0.9])
    direction = np.array([0.0, 0.0, -1.0])
    hits = []
    for fi, tri in enumerate(m.triangles):
        t = ray_tri_z(origin, direction, tri)
        if t is not None:
            hits.append((t, fi))
    if not hits:
        print(f"{name}: NO downward intersection at ({x},{y})")
        continue
    hits_sorted = sorted(hits, key=lambda h: h[0])
    obj_bottom = oz - 0.07273
    print(f"{name}: obj_XY=({x},{y}) obj_bottom_spawn={obj_bottom:.5f}  hits={len(hits)}")
    for t, fi in hits_sorted[:5]:
        hit_z = 0.9 - t
        n = m.face_normals[fi]
        print(f"   t={t:.5f} z={hit_z:.5f} normal={n.round(5)} clearance={(obj_bottom - hit_z)*1000:+.2f} mm")
