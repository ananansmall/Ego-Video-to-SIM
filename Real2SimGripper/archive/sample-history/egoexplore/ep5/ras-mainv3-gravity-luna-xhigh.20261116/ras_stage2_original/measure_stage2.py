import json
from pathlib import Path
import numpy as np
import trimesh
out = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116/ras_stage2_original")
map_path = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/ras_raw.npz")
d = json.loads((out / "coordinate_alignment.json").read_text())
R = np.asarray(d["R"], dtype=float)
z = np.array([0.0, 0.0, 1.0])
unit = lambda x: x / np.linalg.norm(x)
angle = lambda a,b: float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0))))
normal_before = unit(R.T @ z)
normal_after = unit(R @ normal_before)
cloud = trimesh.load(out / "point_cloud.ply", process=False)
points = np.asarray(cloud.vertices)
colors = np.asarray(cloud.colors)[:, :3] if cloud.colors is not None else np.empty((0,3))
near = np.abs(points[:,2]) <= 0.025
m = np.load(map_path)
ids = m["source_frames"]
np.savez(out / "source_frame_ids.npz", source_frames=ids)
summary = {
    "alignment_stage": d["alignment_stage"],
    "source_frames": ids.tolist(),
    "source_frame_count": int(len(ids)),
    "world_points_shape": list(m["points"].shape),
    "aligned_point_count": int(len(points)),
    "aligned_bounds_xyz_m": [points.min(axis=0).tolist(), points.max(axis=0).tolist()],
    "aligned_z_quantiles_m": np.quantile(points[:,2], [0,0.01,0.5,0.99,1]).tolist(),
    "R": R.tolist(), "t": d["t"],
    "rotation_angle_deg": float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))),
    "normal_before_inferred_from_R": normal_before.tolist(),
    "normal_after_R": normal_after.tolist(),
    "pre_tilt_to_z_deg": angle(normal_before,z),
    "post_tilt_to_z_deg": angle(normal_after,z),
    "near_zero_z_point_count_pm25mm": int(near.sum()),
    "near_zero_z_source_rgb_median": np.median(colors[near], axis=0).astype(int).tolist() if colors.size and near.any() else None,
    "alignment_method_detail": d["method_detail"],
}
(out / "gravity_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
