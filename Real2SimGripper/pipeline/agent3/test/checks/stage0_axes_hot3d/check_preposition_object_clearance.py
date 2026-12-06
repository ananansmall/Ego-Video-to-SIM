#!/usr/bin/env python3
"""Conservative package-mesh clearance check for the prepared left arm at F0-F11."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

ap = argparse.ArgumentParser()
for name in ("repo", "package", "candidate", "axis_poses", "out"):
    ap.add_argument(name, type=Path)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

def repo_relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(a.repo.resolve()).as_posix()
    except ValueError:
        return path.as_posix()

s = runpy.run_path(str(a.repo / "pipeline/agent3/stage0/stage0_render.py"))
scene, robot = s["_build_scene"]()
with np.load(a.candidate, allow_pickle=False) as f:
    candidate = {k: f[k] for k in f.files}
with np.load(a.axis_poses, allow_pickle=False) as f:
    axis = {k: f[k] for k in f.files}
for key in ("frames", "q", "joint_names", "base"):
    np.testing.assert_array_equal(candidate[key], axis[key])
mask = np.asarray(candidate["left_preposition_mask"], bool)
assert mask.shape == candidate["frames"].shape and mask.any()
rows = np.flatnonzero(mask)
assert np.array_equal(candidate["frames"][rows], np.arange(12))

geometry_path = a.package / "geometry.json"
geometry = json.loads(geometry_path.read_text())
object_name, spec = next(iter(geometry["objects"].items()))
mesh_path = a.package / spec["mesh"]
mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
object_vertices = np.asarray(mesh.vertices, dtype=float)
object_hull = ConvexHull(object_vertices)
object_edge_pairs = {tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))
                     for tri in object_hull.simplices for i in range(3)}
object_edge_vectors = [object_vertices[b] - object_vertices[a] for a, b in object_edge_pairs]
object_faces = object_hull.equations[:, :3]
left_links = sorted((link for link in robot.get_links() if link.get_name().startswith(
    ("left_arm_", "left_gripper_", "left_realsense_")) and link.get_collision_shapes()),
                    key=lambda link: link.get_name())
assert any("finger" in link.get_name() for link in left_links)

def link_world_vertices(link, shape):
    if hasattr(shape, "get_half_size"):
        half = np.asarray(shape.get_half_size(), dtype=float)
        vertices = np.array(list(itertools.product((-1., 1.), repeat=3))) * half
    else:
        vertices = np.asarray(shape.get_vertices(), dtype=float) * np.asarray(shape.get_scale(), dtype=float)
    local = shape.get_local_pose().to_transformation_matrix()
    vertices = vertices @ local[:3, :3].T + local[:3, 3]
    world = link.entity.get_pose().to_transformation_matrix()
    return vertices @ world[:3, :3].T + world[:3, 3]

frame_rows, pair_rows = [], []
for i in rows:
    robot.set_root_pose(s["base_pose"](*candidate["base"][i]))
    robot.set_qpos(candidate["q"][i])
    object_pose = np.asarray(axis["object"][i], dtype=float)
    obj_world = object_vertices @ object_pose[:3, :3].T + object_pose[:3, 3]
    obj_faces = object_faces @ object_pose[:3, :3].T
    obj_edges = [edge @ object_pose[:3, :3].T for edge in object_edge_vectors]
    per_link = {}
    for link in left_links:
        separations = []
        for shape in link.get_collision_shapes():
            vertices = link_world_vertices(link, shape)
            hull = ConvexHull(vertices)
            quick_axes = [*np.eye(3), *hull.equations[:, :3], *obj_faces]
            def projection_margins(axes):
                margins = []
                for axis_vec in axes:
                    norm = float(np.linalg.norm(axis_vec))
                    if norm <= 1e-10:
                        continue
                    axis_vec = axis_vec / norm
                    p, q = vertices @ axis_vec, obj_world @ axis_vec
                    margins.append(max(float(p.min() - q.max()), float(q.min() - p.max())))
                return margins
            margins = projection_margins(quick_axes)
            if max(margins, default=-float("inf")) > 1e-7:
                separations.append((max(margins), "separating projection lower bound; convex hulls"))
                continue
            axes = [np.cross(a, b) for a in edge_vectors(hull) for b in obj_edges]
            margins.extend(projection_margins(axes))
            separations.append((max(margins), "full convex SAT; convex hulls"))
        if separations:
            per_link[link.get_name()] = min(separations, key=lambda item: item[0])
    closest = min(per_link.items(), key=lambda item: item[1][0]) if per_link else ("", (float("nan"), ""))
    frame = int(candidate["frames"][i])
    frame_rows.append({
        "source_frame": frame,
        "left_links_expected": len(left_links),
        "left_links_resolved": len(per_link),
        "coverage": len(per_link) / len(left_links),
        "closest_left_link": closest[0],
        "signed_sat_margin_lower_bound_mm": closest[1][0] * 1000 if per_link else "",
        "potential_penetration_mm": max(0., -closest[1][0] * 1000) if per_link else "",
        "clearance_lower_bound_mm": max(0., closest[1][0] * 1000) if per_link else "",
        "method": closest[1][1] if per_link else "unknown",
    })
    pair_rows.extend({
        "source_frame": frame, "left_link": name, "object": object_name,
        "signed_sat_margin_lower_bound_mm": result[0] * 1000,
        "potential_penetration_mm": max(0., -result[0] * 1000),
        "clearance_lower_bound_mm": max(0., result[0] * 1000),
        "method": result[1],
    } for name, result in per_link.items())

frame_path = a.out / "left_preposition_object_frames.csv"
pair_path = a.out / "left_preposition_object_pairs.csv"
for path, rows_out in ((frame_path, frame_rows), (pair_path, pair_rows)):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
summary = {
    "candidate": repo_relative(a.candidate),
    "candidate_sha256": hashlib.sha256(a.candidate.read_bytes()).hexdigest(),
    "axis_poses": repo_relative(a.axis_poses),
    "axis_poses_sha256": hashlib.sha256(a.axis_poses.read_bytes()).hexdigest(),
    "package_geometry": repo_relative(geometry_path),
    "package_geometry_sha256": hashlib.sha256(geometry_path.read_bytes()).hexdigest(),
    "object_name": object_name, "object_mesh": repo_relative(mesh_path),
    "object_mesh_sha256": hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
    "mesh_convex": bool(mesh.is_convex),
    "source_frames": candidate["frames"][rows].astype(int).tolist(),
    "left_collision_links_including_fingers": [link.get_name() for link in left_links],
    "coverage_min": min(row["coverage"] for row in frame_rows),
    "all_left_links_resolved_every_frame": all(row["left_links_resolved"] == len(left_links)
                                                for row in frame_rows),
    "worst_approach": min(frame_rows, key=lambda row: float(row["signed_sat_margin_lower_bound_mm"])),
    "interpretation": (
        "SAT uses the actual package GLB vertices and URDF collision vertices. "
        "Positive margins are conservative clearance lower bounds; a negative result "
        "is a potential overlap in the package mesh convex hull, not an exact mesh collision."),
    "temporal_scope": "12 sampled prepared frames F0-F11 only; no continuous swept-volume claim",
    "outputs": {"frame_csv": repo_relative(frame_path), "pair_csv": repo_relative(pair_path)},
}
(a.out / "object_clearance_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({
    "frames": summary["source_frames"], "left_links": len(left_links),
    "coverage_min": summary["coverage_min"],
    "mesh_convex": summary["mesh_convex"],
    "worst_approach": summary["worst_approach"],
    "summary": repo_relative(a.out / "object_clearance_summary.json"),
}, indent=2))
