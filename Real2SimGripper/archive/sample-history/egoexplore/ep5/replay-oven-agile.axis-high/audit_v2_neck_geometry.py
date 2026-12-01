
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def main():
    parser = argparse.ArgumentParser(description="Measure a neck cross-section and compare it with frozen R1 physics.")
    parser.add_argument("package", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pair_file = args.package / "paired_targets.npz"
    z = np.load(pair_file, allow_pickle=False)
    frame = 426
    idx = int(np.flatnonzero(z["src_frames"] == frame)[0])
    object_pose = z["T_world_object"][idx].copy()
    input_bottom_row = object_pose[3].tolist()
    object_pose[3] = [0, 0, 0, 1]
    pad_pose = z["T_world_pad"][idx]
    local_pad = np.linalg.solve(object_pose, pad_pose)
    center = local_pad[:3, 3]
    axis = local_pad[:3, 2]
    jaw_axis = local_pad[:3, 1]
    meshes = {}
    for name in ("case_metric.obj", "case_collision.obj"):
        mesh = trimesh.load(args.package / name, force="mesh", process=False)
        bands = []
        for offset in (-.004, -.002, 0., .001):
            section = mesh.section(plane_normal=axis, plane_origin=center + offset * axis)
            if section is None:
                bands.append({"neck_axis_offset_mm": offset * 1000, "width_mm": None})
                continue
            relative = section.vertices - center
            jaw = relative @ jaw_axis
            surface_points = section.vertices[[int(np.argmin(jaw)), int(np.argmax(jaw))]]
            _, surface_distance, face = trimesh.proximity.closest_point_naive(mesh, surface_points)
            normals = mesh.face_normals[face]
            bands.append({
                "neck_axis_offset_mm": offset * 1000,
                "width_mm": float(np.ptp(jaw) * 1000),
                "support_points_local_m": surface_points.tolist(),
                "face_normal_dot_outward_jaw": (normals @ jaw_axis * [-1, 1]).tolist(),
                "nearest_face_residual_mm": (surface_distance * 1000).tolist(),
            })
        meshes[name] = bands

    trace = np.load(args.trace, allow_pickle=False)
    frames = trace["source_frames"]
    slice_ = (frames >= 499) & (frames <= 520)
    actual_pad = trace["actual_pad"][slice_]
    actual_object = trace["actual_object"][slice_]
    rel = np.linalg.inv(actual_pad) @ actual_object
    slide = np.linalg.norm(rel[:, :3, 3] - rel[0, :3, 3], axis=1)
    turn = Rotation.from_matrix(rel[0, :3, :3].T @ rel[:, :3, :3]).magnitude()
    contact_frames = frames[(frames >= 412) & (frames <= 456) & (trace["bilateral"] > 0)]
    report = {
        "scope": "Frozen V2 candidate geometry and its previously executed oven trace. Human contact correspondence is a separate check.",
        "pair_sha256": hashlib.sha256(pair_file.read_bytes()).hexdigest(),
        "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "geometry_frame": frame,
        "legacy_bottom_row": input_bottom_row,
        "normalization": "In-memory homogeneous-row correction only.",
        "pad_pose_in_flask": local_pad.tolist(),
        "nominal_free_jaw_width_mm": float(1000 * (-.0031 + 2 * z["grip"][idx, 0])),
        "cross_sections": meshes,
        "bilateral_physics_frames_in_412_456": contact_frames.tolist(),
        "frozen_carry_F499_520": {
            "relative_slip_max_mm": float(slide.max() * 1000),
            "relative_turn_max_deg": float(np.rad2deg(turn).max()),
            "bilateral_frames": int((trace["bilateral"][slice_] > 0).sum()),
        },
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["frozen_carry_F499_520"], indent=2))


if __name__ == "__main__":
    main()
