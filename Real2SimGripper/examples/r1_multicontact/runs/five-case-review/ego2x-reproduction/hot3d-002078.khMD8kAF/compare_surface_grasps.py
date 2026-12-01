"""Compare archived R1 contact targets with one mesh-derived object-frame grasp.

This diagnostic evaluates jaw face centres along the closing axis, not contact
forces, whole-robot collision, or the full Ego2X pipeline.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

pair_dir, out = map(Path, sys.argv[1:])
pair_path = pair_dir / "paired_targets.npz"
debug_path = pair_dir / "retarget_debug.npz"
mesh_path = Path(json.loads((pair_dir / "geometry.json").read_text())["objects"]["can"]["mesh"])
with np.load(pair_path, allow_pickle=False) as pair, np.load(debug_path, allow_pickle=False) as debug:
    frames = pair["src_frames"]
    obj = pair["T_world_object"]
    old = np.linalg.solve(obj, pair["T_world_pad"])
    raw = np.linalg.solve(debug["obj_source"], debug["pad_source"])
    hand = debug["J"][:, [4, 8]]
    landmarks = np.einsum("nji,nkj->nki", debug["obj_source"][:, :3, :3],
                          hand - debug["obj_source"][:, None, :3, 3])
    start, stop = (int(debug[k]) for k in ("grasp", "release"))
    q_old = pair["grip"]
    q_raw = debug["jv"]
    mapped_obj = debug["fixture"] @ debug["obj_source"]
assert len(raw) == len(old) == len(frames)
rows = np.flatnonzero((frames >= start) & (frames < stop))
seed = old[rows[len(rows)//2]]
R = seed[:3, :3]
mesh = trimesh.load(mesh_path, force="mesh")
tri = mesh.triangles @ R
normals = mesh.face_normals @ R

# Ray along jaw y axis, by barycentric intersection in its perpendicular xz plane.
uv = tri[:, :, [0, 2]]
du, dv = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
det = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
keep = np.abs(det) > 1e-15
uv, du, dv, det, tri, normals = (x[keep] for x in (uv, du, dv, det, tri, normals))

def faces_at(point):
    delta = point - uv[:, 0]
    u = (delta[:, 0]*dv[:, 1] - delta[:, 1]*dv[:, 0]) / det
    v = (du[:, 0]*delta[:, 1] - du[:, 1]*delta[:, 0]) / det
    hit = np.flatnonzero((u >= -1e-8) & (v >= -1e-8) & (u+v <= 1+1e-8))
    if len(hit) < 2:
        return None
    y = tri[hit, 0, 1] + u[hit]*(tri[hit, 1, 1]-tri[hit, 0, 1]) + v[hit]*(tri[hit, 2, 1]-tri[hit, 0, 1])
    i, j = np.argmin(y), np.argmax(y)
    return y[i], y[j], -normals[hit[i], 1], normals[hit[j], 1]

centre = seed[:3, 3] @ R
# Same attitude as existing grasp.  Score an across-mesh chord against the
# observed fingertips, with a lower bound on normal opposition and jaw aperture.
hint = np.median(landmarks[rows], axis=0) @ R
hint = hint[np.argsort(hint[:, 1])]
candidates = []
for dx in np.arange(-12, 13, 2)*.001:
    for dz in np.arange(-12, 13, 2)*.001:
        x, z = centre[[0, 2]] + [dx, dz]
        hit = faces_at([x, z])
        if hit is None:
            continue
        low, high, n_low, n_high = hit
        width = high - low
        if not (.0005 < width < .0969 and min(n_low, n_high) >= .7):
            continue
        points = np.array([[x, low, z], [x, high, z]])
        score = np.linalg.norm(points-hint, axis=1).mean()
        candidates.append((score, x, z, low, high, n_low, n_high))
assert candidates, "no opposed surface chord within the evaluation window"
_, x, z, low, high, n_low, n_high = min(candidates)
local = seed.copy()
local[:3, 3] = R @ [x, (low+high)/2, z]
q_surface = (high-low-.0005+.0031)/2
surface = np.broadcast_to(local, old.shape)

def measure(pose, joints, values):
    rot = pose[:3, :3]
    vertices = np.array([[i*.030, j*.005, k*.020]
                         for i in (-1,1) for j in (-1,1) for k in (-1,1)])
    # Approximate clearance of both finger collision boxes relative to object bottom.
    world = obj[values] @ pose
    half_span = max(0., joints.sum()-.0031)/2
    boxes = np.concatenate([vertices + [0., s*(half_span+.005), 0.] for s in (-1,1)])
    jaw_bottom = np.min((boxes @ world[:3,:3].T + world[:3,3])[:, 2])
    object_bottom = np.min(mesh.vertices @ obj[values,2,:3] + obj[values,2,3])
    # Use the same candidate ray calculation for poses with rotated jaw axes.
    if not np.allclose(rot, R, atol=1e-6):
        return None, (jaw_bottom-object_bottom)*1000
    c = pose[:3, 3] @ R
    hit = faces_at(c[[0, 2]])
    if hit is None:
        return None, (jaw_bottom-object_bottom)*1000
    lo, hi, _, _ = hit
    return (1000*np.array([lo-(c[1]-half_span), (c[1]+half_span)-hi])).tolist(), (jaw_bottom-object_bottom)*1000

records = []
summary = {}
for name, p, q in [("archived_object_locked", old, q_old),
                    ("surface_locked", surface, np.full_like(q_old, q_surface))]:
    for i in rows:
        gap, zmm = measure(p[i], q[i], i)
        records.append([name, int(frames[i]), *(gap or ["", ""]), zmm])
    take = [r for r in records if r[0]==name]
    finite = [r[2:4] for r in take if r[2]!=""]
    gaps = np.array(finite)
    summary[name] = dict(rows=len(take), comparable_rows=len(finite),
                         mean_abs_jaw_axis_gap_mm=float(np.abs(gaps).mean()) if finite else None,
                         two_pad_band_rows=int(((gaps >= -4.5) & (gaps <= 5.5)).all(axis=1).sum()) if finite else 0,
                         min_finger_bottom_above_object_bottom_mm=float(min(r[-1] for r in take)),
                         local_center_step_max_mm=float(1000*np.linalg.norm(np.diff(p[rows,:3,3],axis=0),axis=1).max()))
with (out/"per_frame.csv").open("w", newline="") as stream:
    w = csv.writer(stream)
    w.writerow(["method", "source_frame", "negative_jaw_axial_gap_mm", "positive_jaw_axial_gap_mm",
                "finger_box_bottom_above_object_bottom_mm"])
    w.writerows(records)
summary["source"] = dict(pair_sha256=hashlib.sha256(pair_path.read_bytes()).hexdigest(),
                         mesh_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
                         frames=[start, stop-1],
                         object_reference_vs_rigidly_mapped_gt_max_mm=float(1000*np.linalg.norm(
                             mapped_obj[rows,:3,3]-obj[rows,:3,3],axis=1).max()),
                         raw_wrist_object_local_step_max_mm=float(1000*np.linalg.norm(
                             np.diff(raw[rows,:3,3],axis=0),axis=1).max()))
summary["mesh_grasp"] = dict(candidate_count=len(candidates), jaw_width_mm=1000*(high-low),
                             opposition_cos=[n_low,n_high], center_change_mm=float(1000*np.linalg.norm(local[:3,3]-seed[:3,3])))
(out/"metrics.json").write_text(json.dumps(summary, indent=2)+"\n")
print(json.dumps(summary, indent=2))
