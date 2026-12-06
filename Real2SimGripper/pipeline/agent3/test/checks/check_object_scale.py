"""Measure closing-line clearance for object-only and uniform scene scale hypotheses."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh


def check(trace_path, anchors_path, mesh_path, frames, factors):
    if not all(np.isfinite(s) and s > 0 for s in factors):
        raise ValueError("mesh scales must be finite and positive")
    mesh = trimesh.load(mesh_path, force="mesh", process=False, skip_materials=True)
    vertices = np.asarray(mesh.vertices)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    rows = []
    with np.load(trace_path) as trace, np.load(anchors_path) as anchors:
        for frame in frames:
            source_row, = np.flatnonzero(trace["src_frames"] == frame)
            object_row, = np.flatnonzero(anchors["src_frames"] == frame)
            pad_from_object = np.linalg.inv(trace["T_world_pad"][source_row]) @ anchors["T_world_object"][object_row]
            for s in factors:
                for mode in ("object_only", "scene_and_target"):
                    if mode == "object_only":
                        scaled = (vertices - center) * s + center
                        pad_xyz = scaled @ pad_from_object[:3, :3].T + pad_from_object[:3, 3]
                    else:
                        # Applying one world similarity to mesh, pad and object scales their relative translation too.
                        pad_xyz = s * (vertices @ pad_from_object[:3, :3].T + pad_from_object[:3, 3])
                    hull = cv2.convexHull(np.ascontiguousarray(pad_xyz[:, [0, 2]], dtype=np.float32))
                    signed = cv2.pointPolygonTest(hull, (0., 0.), True)
                    rows.append(dict(source_frame=frame, mode=mode, scale=s, closing_line_hits_hull=signed >= 0,
                                     closing_line_clearance_mm=1000*max(0., -signed),
                                     width_along_closing_axis_mm=1000*np.ptp(pad_xyz[:, 1])))
    return dict(mesh_extents_mm=(1000*np.ptp(vertices, axis=0)).tolist(),
                rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "anchors", "mesh"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--scales", type=float, nargs="+", required=True)
    args = ap.parse_args()
    print(json.dumps(check(args.trace, args.anchors, args.mesh, args.frames, args.scales), indent=2, allow_nan=False))
