"""Recover the initial bottle contact and a visible floor from cached RAS data."""

import json
import pickle

import numpy as np
import trimesh
from scipy.ndimage import binary_dilation, distance_transform_edt


def masks_by_frame(all_masks):
    masks = {}
    for category, instances in all_masks.items():
        for instance in instances:
            for item in instance:
                frame = int(item["frame_id"])
                masks.setdefault(frame, {}).setdefault(category, []).append(
                    np.asarray(item["mask"], dtype=bool)
                )
    return masks


def fit_contact_plane(points):
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 30:
        raise ValueError("F0 has too few valid table points near the bottle")
    rng = np.random.default_rng(40)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(250):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        inliers = np.abs((points - a) @ (normal / length)) <= .015
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 30:
        raise ValueError("F0 table contact plane has too few inliers")
    center = points[best].mean(axis=0)
    _, _, axes = np.linalg.svd(points[best] - center, full_matrices=False)
    normal = axes[-1]
    residual = np.median(np.abs((points[best] - center) @ normal))
    return center, normal, float(residual * 1000)


def initial_contact(points, masks):
    table = np.logical_or.reduce(masks["table"])
    bottle = np.logical_or.reduce(masks["plastic bottle"])
    ring = binary_dilation(bottle, iterations=18) & table & ~bottle
    center, normal, residual = fit_contact_plane(points[ring])
    observed_bottle = points[bottle]
    observed_bottle = observed_bottle[np.isfinite(observed_bottle).all(axis=1)]
    distances = np.abs((observed_bottle - center) @ normal)
    contact = observed_bottle[distances <= .008]
    if len(contact) < 5:
        raise ValueError("F0 bottle mask has too few points near its table contact plane")
    anchor = np.median(contact, axis=0)
    return {
        "frame": 0,
        "support": "table",
        "plane_center_room_m": center.tolist(),
        "plane_normal_room": normal.tolist(),
        "bottle_points_near_plane_center_room_m": anchor.tolist(),
        "plane_fit_median_residual_mm": residual,
        "bottle_nearest_plane_distance_mm": float(distances.min() * 1000),
        "bottle_mask_pixels": int(bottle.sum()),
        "table_ring_pixels": int(ring.sum()),
        "bottle_contact_points": len(contact),
    }


def visible_floor(point_maps, images, masks, required_xy):
    """Make one continuous z=0 floor through the captured room and all supports."""
    floor_band = .04
    cell_size = .035
    samples, colors = [], []
    for i, point_map in enumerate(point_maps):
        points = point_map[::3, ::3]
        selected = np.isfinite(points).all(axis=2) & (np.abs(points[:, :, 2]) <= floor_band)
        for instances in masks.get(i, {}).values():
            for mask in instances:
                selected &= ~mask[::3, ::3]
        samples.append(points[selected])
        colors.append(np.asarray(images[i], dtype=np.uint8)[::3, ::3][selected])
    xyz = np.concatenate(samples)
    rgb = np.concatenate(colors)
    if len(xyz) < 100:
        raise ValueError("Cached RAS point maps have too few near-floor observations")

    observed_low, observed_high = np.quantile(xyz[:, :2], [.005, .995], axis=0)
    inside = ((xyz[:, :2] >= observed_low) & (xyz[:, :2] <= observed_high)).all(axis=1)
    low = np.minimum(observed_low, required_xy.min(axis=0)) - .20
    high = np.maximum(observed_high, required_xy.max(axis=0)) + .20
    shape = tuple(np.ceil((high - low) / cell_size).astype(int))
    ij = np.floor((xyz[inside, :2] - low) / cell_size).astype(int)
    ids = np.ravel_multi_index(ij.T, shape)
    counts = np.bincount(ids, minlength=np.prod(shape)).reshape(shape)
    sums = np.stack([
        np.bincount(ids, weights=rgb[inside, c], minlength=np.prod(shape)).reshape(shape)
        for c in range(3)
    ], axis=2)
    known = counts >= 3
    if not known.any():
        raise ValueError("No supported floor color cells")
    distance, nearest = distance_transform_edt(~known, return_indices=True)
    measured = tuple(nearest)
    measured_color = sums[measured] / counts[measured][:, :, None]
    typical_color = np.median(sums[known] / counts[known][:, None], axis=0)
    weight = np.clip(1.0 - distance * cell_size / .35, 0.0, 1.0)[:, :, None]
    floor_color = np.rint(weight * measured_color + (1.0 - weight) * typical_color).astype(np.uint8)

    # Shared vertices make the complete rectangle one connected surface.
    nx, ny = shape
    grid = np.indices((nx + 1, ny + 1)).reshape(2, -1).T
    xy = low + cell_size * grid
    vertices = np.column_stack((xy, np.zeros(len(xy))))
    indices = np.arange(len(grid)).reshape(nx + 1, ny + 1)
    a, b = indices[:-1, :-1].ravel(), indices[1:, :-1].ravel()
    c, d = indices[1:, 1:].ravel(), indices[:-1, 1:].ravel()
    faces = np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    color = floor_color[np.minimum(grid[:, 0], nx - 1), np.minimum(grid[:, 1], ny - 1)]
    floor = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=color, process=False)
    return floor, {
        "node": "floor_0",
        "height_room_m": 0.0,
        "grid_cell_m": cell_size,
        "observed_points": int(inside.sum()),
        "observed_color_cells": int(known.sum()),
        "mesh_cells": int(nx * ny),
        "bounds_room_m": floor.bounds.tolist(),
        "source": "Continuous floor covers the observed room, furniture and source camera route. Unobserved cells use a blend to the median observed floor color.",
    }

def build_source_geometry(baseline, support_xy):
    ras = baseline / "ras"
    manifest = json.loads((ras / "source_manifest.json").read_text())
    frames = manifest["extrinsic_source_frames"]
    if not frames or frames[0] != 0:
        raise ValueError("Expected original source F0 as the first sampled RAS frame")
    with (ras / "_pre_dedup_masks.pkl").open("rb") as stream:
        cache = pickle.load(stream)
    masks = masks_by_frame(cache["all_masks"])
    point_maps = cache["world_points"]
    if len(point_maps) != len(frames):
        raise ValueError("Cached point maps do not match the source-frame manifest")
    contact = initial_contact(point_maps[0], masks[0])
    cameras = np.stack([np.loadtxt(ras / "extrinsics" / f"{i}.txt") for i in range(len(frames))])
    centers = -np.einsum("nij,nj->ni", cameras[:, :3, :3].transpose(0, 2, 1), cameras[:, :3, 3])
    floor, evidence = visible_floor(point_maps, cache["images_dict"], masks,
                                    np.vstack((support_xy, centers[:, :2])))
    return contact, floor, evidence

