import json
from pathlib import Path
import numpy as np
import trimesh
base = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116")
out = base / "ras_stage2_complete"
map_path = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/ras_raw.npz")
old_scale = 1.649349
scale_source = "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-reference-readback/ras_stage2_vs_old_scene.json"
d = json.loads((out / "coordinate_alignment.json").read_text())
R = np.asarray(d["R"], dtype=float)
t = np.asarray(d["t"], dtype=float)
info = d["method_detail"]
n0 = np.asarray(info["selected_floor_normal"], dtype=float)
z = np.array([0.0, 0.0, 1.0])
unit = lambda x: x / np.linalg.norm(x)
angle = lambda a,b: float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0))))
n1 = unit(R @ n0)
pre_floor = np.asarray(info["floor_centroid"], dtype=float)
anchor = R @ pre_floor + t
cloud = trimesh.load(out / "point_cloud.ply", process=False)
points = np.asarray(cloud.vertices)
colors = np.asarray(cloud.colors)[:, :3] if cloud.colors is not None else np.empty((0, 3))
near = np.abs(points[:, 2]) <= 0.025
m = np.load(map_path)
ids = m["source_frames"]
np.savez(out / "source_frame_ids.npz", source_frames=ids)
qxy = np.quantile(points[near, :2], [0.01, 0.99], axis=0) if near.any() else None
metric_bounds = (((qxy - anchor[:2]) * old_scale).tolist() if qxy is not None else None)
summary = {
    "alignment_stage": d["alignment_stage"],
    "unit_status": "unscaled VGGT-Omega map units; do not interpret cloud heights as meters",
    "source_video": "/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4",
    "source_map": str(map_path),
    "source_frames": ids.tolist(),
    "source_frame_count": int(len(ids)),
    "world_points_shape": list(m["points"].shape),
    "aligned_point_count": int(len(points)),
    "aligned_bounds_raw_map_units": [points.min(axis=0).tolist(), points.max(axis=0).tolist()],
    "aligned_z_quantiles_raw_map_units": np.quantile(points[:, 2], [0, 0.01, 0.5, 0.99, 1]).tolist(),
    "R": R.tolist(), "t_raw_map_units": t.tolist(),
    "rotation_angle_deg_from_raw_vggt_axes": float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1)))),
    "selected_floor_normal_before_alignment": n0.tolist(),
    "selected_floor_normal_after_alignment": n1.tolist(),
    "pre_alignment_oriented_angle_to_positive_z_deg": angle(n0, z),
    "pre_alignment_unoriented_plane_tilt_deg": min(angle(n0, z), angle(n0, -z)),
    "post_alignment_normal_error_to_positive_z_deg": angle(n1, z),
    "floor_anchor_before_raw_map_units": pre_floor.tolist(),
    "floor_anchor_after_raw_map_units": anchor.tolist(),
    "near_zero_band_abs_z_raw_map_units_le_0_025_point_count": int(near.sum()),
    "near_zero_band_source_rgb_median_0_255": np.median(colors[near], axis=0).astype(int).tolist() if colors.size and near.any() else None,
    "near_zero_band_xy_bounds_raw_map_units_q01_q99": qxy.tolist() if qxy is not None else None,
    "old_scene_scale_for_preview_only": {"factor": old_scale, "source": scale_source, "meaning": "estimated meters per raw map unit from the existing ep5 calibration; preview only"},
    "near_zero_band_xy_bounds_m_estimate_relative_to_floor_anchor": metric_bounds,
    "alignment_method_detail": info,
}
for target in [base / "ras_stage2_original" / "gravity_metrics.json", out / "gravity_metrics.json"]:
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
