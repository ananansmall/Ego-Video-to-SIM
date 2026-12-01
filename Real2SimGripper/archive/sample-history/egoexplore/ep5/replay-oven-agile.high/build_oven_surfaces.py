"""Rebuild static oven surface collision meshes from the same-source registered RAS RGB-D."""
import json
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "examples/egoexplore/ep5/registration-keyframes.ruwkkg2l"
OUT = Path(__file__).resolve().parent / "scene_assets"
BASE = ROOT / "examples/egoexplore/ep5/replay-next.e5kCas/scene_assets"
raw = np.load(SOURCE / "ras_raw.npz")
cal = json.loads((SOURCE / "camera_mount_local_floor_1.json").read_text())
audit = json.loads((BASE / "scene_audit.json").read_text())
scale = float(cal["scale"])
rotation, translation = np.asarray(cal["rotation"]), np.asarray(cal["translation"])
shift = np.asarray(audit["world_shift_xy"])

def registered_surface(frame, roi, bounds, name, confidence_quantile):
    row = int(np.flatnonzero(raw["source_frames"] == frame)[0])
    xyz, confidence, rgb = raw["points"][row], raw["confidence"][row], raw["rgb"][row]
    x0, y0, x1, y1 = roi
    height, width = confidence.shape
    X = slice(round(x0 * width / 1920), round(x1 * width / 1920))
    Y = slice(round(y0 * height / 970), round(y1 * height / 970))
    points = xyz[Y, X].copy()
    conf, colors = confidence[Y, X], rgb[Y, X]
    points = scale * (points @ rotation.T) + translation
    points[:, :, :2] += shift
    lo, hi = np.asarray(bounds["lo"]).copy(), np.asarray(bounds["hi"]).copy()
    lo[:2] += shift
    hi[:2] += shift
    valid = np.isfinite(points).all(2) & (conf >= np.quantile(conf[np.isfinite(conf)], confidence_quantile))
    valid &= ((points[:, :, 0] >= lo[0]) & (points[:, :, 0] <= hi[0]) &
              (points[:, :, 1] >= lo[1]) & (points[:, :, 1] <= hi[1]) &
              (points[:, :, 2] >= lo[2]) & (points[:, :, 2] <= hi[2]))
    ids = np.full(valid.shape, -1, dtype=np.int64)
    ids[valid] = np.arange(valid.sum())
    vertices, colors, faces = points[valid], colors[valid], []
    for y in range(valid.shape[0] - 1):
        for x in range(valid.shape[1] - 1):
            cell = [(y, x), (y, x + 1), (y + 1, x + 1), (y + 1, x)]
            if not all(valid[a, b] for a, b in cell):
                continue
            ix = [ids[a, b] for a, b in cell]
            if max(np.linalg.norm(vertices[ix[k]] - vertices[ix[(k + 1) % 4]]) for k in range(4)) > .035:
                continue
            faces.extend(([ix[0], ix[1], ix[2]], [ix[0], ix[2], ix[3]]))
    if len(faces) < 100:
        raise RuntimeError(f"{name}: only {len(faces)} triangles from {valid.sum()} points")
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), vertex_colors=colors, process=False)
    mesh.export(OUT / f"{name}.obj")
    return mesh

door = registered_surface(380, (640, 120, 1010, 860), audit["oven_door_point_bounds"], "oven_door", .55)
cavity = registered_surface(394, (760, 300, 1120, 700), audit["oven_cavity_bounds"], "oven_cavity", .50)
visual = trimesh.Scene()
visual.add_geometry(door, node_name="oven_door")
visual.add_geometry(cavity, node_name="oven_cavity")
visual.export(OUT / "oven_surfaces.glb")
print(json.dumps({name: {"vertices": len(mesh.vertices), "faces": len(mesh.faces), "bounds": mesh.bounds.tolist()}
                  for name, mesh in (("oven_door", door), ("oven_cavity", cavity))}, indent=2))
