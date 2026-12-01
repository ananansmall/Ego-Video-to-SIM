"""Level a local upward collision surface under an upright object's footprint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
import trimesh


def footprint_samples(collider, spacing):
    bottom = float(collider.bounds[0, 2])
    ring = collider.vertices[np.abs(collider.vertices[:, 2] - bottom) < 1e-6, :2]
    if len(ring) < 3 or np.linalg.matrix_rank(ring - ring.mean(axis=0)) < 2:
        raise ValueError("The collision asset has no planar bottom footprint")
    hull = ConvexHull(ring)
    radius = float(np.linalg.norm(ring, axis=1).max())
    grid = np.arange(-radius, radius + spacing, spacing)
    points = np.array([(x, y) for x in grid for y in grid])
    inside = np.all(points @ hull.equations[:, :2].T + hull.equations[:, 2] <= 0, axis=1)
    return np.vstack([points[inside], ring[hull.vertices]]), radius, bottom


def support_heights(mesh, faces, footprint_xy):
    triangles = mesh.triangles[faces]
    a = triangles[:, 0]
    u, v = triangles[:, 1] - a, triangles[:, 2] - a
    determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    active = np.abs(determinant) > 1e-12
    if not active.any():
        return np.empty(0)
    a, u, v, determinant = a[active], u[active], v[active], determinant[active]
    x = footprint_xy[:, None, 0] - a[None, :, 0]
    y = footprint_xy[:, None, 1] - a[None, :, 1]
    b = (x * v[:, 1] - y * v[:, 0]) / determinant
    c = (y * u[:, 0] - x * u[:, 1]) / determinant
    hit = (b >= -1e-6) & (c >= -1e-6) & (b + c <= 1 + 1e-6)
    z = np.where(hit, a[:, 2] + b * u[:, 2] + c * v[:, 2], -np.inf).max(1)
    return z[np.isfinite(z)]


def repair(support, collider, center, args):
    points, radius, bottom = footprint_samples(collider, args.sample_spacing_m)
    footprint_xy = points + center[:2]
    near_expected_height = np.abs(support.triangles.mean(1)[:, 2] - (center[2] + bottom))
    faces = (support.face_normals[:, 2] > .5) & (near_expected_height < args.search_height_m)
    before = support_heights(support, faces, footprint_xy)
    coverage = len(before) / len(points)
    if coverage < args.min_coverage:
        raise ValueError(f"Support coverage {coverage:.3f} is below {args.min_coverage:.3f}")

    level = float(np.median(before))
    relief = float(np.ptp(before))
    vertices = support.vertices.copy()
    if relief > args.max_final_relief_m:
        distance = np.linalg.norm(vertices[:, :2] - center[:2], axis=1)
        band = (vertices[:, 2] >= before.min() - .002) & (vertices[:, 2] <= before.max() + .002)
        outer_radius = radius + args.core_margin_m + args.blend_width_m
        weight = np.clip((outer_radius - distance) / args.blend_width_m, 0, 1) * band
        weight = weight * weight * (3 - 2 * weight)
        vertices[:, 2] += weight * (level - vertices[:, 2])

    displacement = np.abs(vertices[:, 2] - support.vertices[:, 2])
    if displacement.max() > args.max_vertex_move_m:
        raise ValueError("Local support repair exceeds the maximum vertex displacement")
    fixed = trimesh.Trimesh(vertices=vertices, faces=support.faces, process=False)
    after = support_heights(fixed, faces, footprint_xy)
    after_coverage = len(after) / len(points)
    if after_coverage < args.min_coverage or np.ptp(after) > args.max_final_relief_m:
        raise ValueError("Repaired collision surface fails the support coverage or relief check")
    return fixed, {
        "before_relief_mm": relief * 1000,
        "after_relief_mm": float(np.ptp(after) * 1000),
        "before_coverage": coverage,
        "after_coverage": after_coverage,
        "vertices_changed": int(np.count_nonzero(displacement)),
        "max_vertex_move_mm": float(displacement.max() * 1000),
        "original_anchor_xy": center[:2].tolist(),
        "repaired_anchor_center": [*center[:2].tolist(), float(after.max() - bottom + .001)],
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("support", type=Path)
    parser.add_argument("object_collision", type=Path)
    parser.add_argument("output_collision", type=Path)
    parser.add_argument("--object-center", nargs=3, type=float, required=True,
                        metavar=("X", "Y", "Z"))
    parser.add_argument("--sample-spacing-m", type=float, default=.003)
    parser.add_argument("--search-height-m", type=float, default=.03)
    parser.add_argument("--core-margin-m", type=float, default=.016)
    parser.add_argument("--blend-width-m", type=float, default=.013)
    parser.add_argument("--min-coverage", type=float, default=.95)
    parser.add_argument("--max-final-relief-m", type=float, default=.002)
    parser.add_argument("--max-vertex-move-m", type=float, default=.012)
    args = parser.parse_args()
    positive = [args.sample_spacing_m, args.search_height_m, args.core_margin_m,
                args.blend_width_m, args.min_coverage, args.max_final_relief_m, args.max_vertex_move_m]
    if not np.isfinite([*positive, *args.object_center]).all() or min(positive) <= 0 or args.min_coverage > 1:
        parser.error("Expected finite coordinates and positive limits, with coverage at most 1")
    if args.output_collision.resolve() in (args.support.resolve(), args.object_collision.resolve()):
        parser.error("Choose a separate output collision file")

    support = trimesh.load(args.support, force="mesh", process=False)
    collider = trimesh.load(args.object_collision, force="mesh", process=False)
    fixed, report = repair(support, collider, np.asarray(args.object_center), args)
    if report["vertices_changed"]:
        fixed.export(args.output_collision, include_texture=False)
    else:
        args.output_collision.write_bytes(args.support.read_bytes())
    report.update(support_sha256=sha256(args.support), object_collision_sha256=sha256(args.object_collision),
                  repaired_collision_sha256=sha256(args.output_collision))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
