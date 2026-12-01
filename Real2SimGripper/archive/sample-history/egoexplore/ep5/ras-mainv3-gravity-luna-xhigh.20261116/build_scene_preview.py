import json
from pathlib import Path
import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

base = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116")
out = base / "ras_stage2_complete"
map_path = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/ras_raw.npz")
audit_path = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-reference-readback/ras_stage2_vs_old_scene.json")
scale = 1.649349
align = json.loads((out / "coordinate_alignment.json").read_text())
metrics = json.loads((out / "gravity_metrics.json").read_text())
old_audit = json.loads(audit_path.read_text())
R = np.asarray(align["R"], dtype=np.float64)
t = np.asarray(align["t"], dtype=np.float64)
pre_anchor = np.asarray(align["method_detail"]["floor_centroid"], dtype=np.float64)
post_anchor = R @ pre_anchor + t
m = np.load(map_path)
raw = m["points"][:, ::3, ::3].reshape(-1, 3)
rgb = m["rgb"][:, ::3, ::3].reshape(-1, 3)
valid = np.isfinite(raw).all(axis=1)
raw = raw[valid].astype(np.float32)
rgb = rgb[valid].astype(np.uint8)
aligned = raw @ R.T.astype(np.float32) + t.astype(np.float32)
cloud = trimesh.load(out / "point_cloud.ply", process=False)
cloud_points = np.asarray(cloud.vertices, dtype=np.float32)
max_alignment_delta = float(np.max(np.linalg.norm(cloud_points - aligned, axis=1)))
pre_m = (raw - pre_anchor).astype(np.float32) * scale
after_m = (aligned - post_anchor).astype(np.float32) * scale
near_floor = np.abs(aligned[:, 2]) <= 0.025
xy = aligned[near_floor, :2]
bounds = np.quantile(xy, [0.01, 0.99], axis=0)
xmin, ymin = bounds[0]
xmax, ymax = bounds[1]
corners_after_raw = np.array([[xmin, ymin, 0.0], [xmax, ymin, 0.0], [xmax, ymax, 0.0], [xmin, ymax, 0.0]])
corners_after_m = ((corners_after_raw - post_anchor) * scale).astype(np.float32)
corners_before_m = corners_after_m @ R.astype(np.float32)
faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
floor_rgb = np.median(rgb[near_floor], axis=0).astype(np.uint8)
rgba = np.r_[floor_rgb, 255]

trimesh.points.PointCloud(raw, colors=rgb).export(out / "source_rgb_points_unscaled_visual_only.ply")
trimesh.points.PointCloud(after_m, colors=rgb).export(out / "source_rgb_points_estimated_m_visual_only.ply")
floor_mesh = trimesh.Trimesh(vertices=corners_after_m, faces=faces, process=False)
floor_mesh.visual.vertex_colors = np.tile(rgba, (4, 1))
floor_mesh.export(out / "floor_visual_estimated_m.glb")
with (out / "floor_collision_estimated_m.mtl").open("w", encoding="utf-8") as f:
    kd = floor_rgb.astype(float) / 255.0
    f.write("newmtl source_rgb_floor\nKd %.6f %.6f %.6f\nKa %.6f %.6f %.6f\nillum 1\n" % (*kd, *kd))
with (out / "floor_collision_estimated_m.obj").open("w", encoding="utf-8") as f:
    f.write("# Static two-triangle collision floor; z=0; estimated scale from old ep5 calibration.\nmtllib floor_collision_estimated_m.mtl\no floor_collision_z0\nusemtl source_rgb_floor\n")
    for v in corners_after_m:
        f.write("v %.9f %.9f %.9f\n" % tuple(v))
    f.write("f 1 2 3\nf 1 3 4\n")

sample_ids = np.linspace(0, len(raw) - 1, min(60000, len(raw)), dtype=np.int64)
pts_a, pts_b = pre_m[sample_ids], after_m[sample_ids]
cols = rgb[sample_ids].astype(float) / 255.0
allp = np.concatenate([pts_a, pts_b], axis=0)
lim = np.quantile(allp, [0.01, 0.99], axis=0)
center = (lim[0] + lim[1]) / 2
span = lim[1] - lim[0]
span[span < 1e-3] = 1.0
plane_color = floor_rgb.astype(float) / 255.0
fig = plt.figure(figsize=(16, 7.5), dpi=160, facecolor="white")
for j, (pts, polygon, title) in enumerate([
    (pts_a, corners_before_m, "Before: raw VGGT axes; floor plane is tilted"),
    (pts_b, corners_after_m, "After: original mainv3 Stage2 strict gravity; floor collision at z=0"),
]):
    ax = fig.add_subplot(1, 2, j + 1, projection="3d")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=cols, s=0.4, marker=".", alpha=0.82, linewidths=0, depthshade=False)
    poly = Poly3DCollection([polygon], facecolor=(*plane_color, 0.25), edgecolor=(0.12, 0.12, 0.12, 0.9), linewidth=0.8)
    ax.add_collection3d(poly)
    ax.set_xlim(center[0] - span[0] / 2, center[0] + span[0] / 2)
    ax.set_ylim(center[1] - span[1] / 2, center[1] + span[1] / 2)
    ax.set_zlim(center[2] - span[2] / 2, center[2] + span[2] / 2)
    ax.set_box_aspect(span.copy())
    ax.view_init(elev=24, azim=-60)
    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xlabel("X (m; old scale estimate)", labelpad=5)
    ax.set_ylabel("Y (m; old scale estimate)", labelpad=5)
    ax.set_zlabel("Z (m; old scale estimate)", labelpad=4)
    ax.tick_params(labelsize=7, pad=0)
fig.suptitle("EgoExplorer ep5 | same-source VGGT-Omega RGB points before and after RAS mainv3 gravity alignment", fontsize=14, y=0.98)
fig.text(0.5, 0.035, "RGB points are visual only. Brown floor surface is a diagnostic collision plane at z=0, colored from near-floor source RGB. Scale 1.649349x is the old ep5 estimate for display; absolute scale/old R1 registration are not revalidated here.", ha="center", fontsize=9)
fig.tight_layout(rect=[0.02, 0.07, 0.98, 0.94])
preview = out / "gravity_before_after_rgb_floor.png"
fig.savefig(preview, dpi=160)
plt.close(fig)
summary = {
    "source_map_sha256": "2cd85711f59be01509eb5b4f35790c334eaeb0ddfa8b38a645ef04f229abe9a4",
    "source_frames": m["source_frames"].tolist(),
    "alignment_stage": align["alignment_stage"],
    "max_point_difference_from_mainv3_aligned_ply_raw_units": max_alignment_delta,
    "source_rgb_point_count": int(len(raw)),
    "visualization_scale_factor": scale,
    "scale_source": str(audit_path),
    "scale_scope": "old ep5 estimate used for display geometry only; raw Stage2 remains unscaled",
    "floor_collision_z_estimated_m": 0.0,
    "floor_collision_bounds_xy_estimated_m": [corners_after_m.min(axis=0)[:2].tolist(), corners_after_m.max(axis=0)[:2].tolist()],
    "floor_rgb_median_from_near_z0_source_points": floor_rgb.tolist(),
    "near_floor_band_raw_map_units": 0.025,
    "point_role": "visual only; no collision",
    "floor_role": "static two-triangle collision surface; diagnostic; exact support footprint not independently verified",
    "old_scene_comparison": old_audit,
    "preview": str(preview),
}
(out / "scene_preview_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
