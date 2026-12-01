"""Read the source-axis VGGT-Omega map provided by Real2SimGripper."""
import numpy as np
import trimesh


def load_frozen_map(path):
    with np.load(path, allow_pickle=False) as data:
        frames = data["source_frames"]
        colors = data["rgb"]
        points = data["points"]
        confidence = data["confidence"]
        w2c = data["w2c"]
        depths = data["depth"]
        intrinsic = data["K_mean"]
    if (frames.ndim != 1 or not len(frames) or np.any(np.diff(frames) <= 0)
            or w2c.shape != (len(frames), 4, 4)
            or colors.shape != points.shape or confidence.shape != colors.shape[:3]):
        raise ValueError("Invalid real2simgripper RAS map frame axis or geometry")
    finite = np.isfinite(points).all(axis=-1) & np.isfinite(confidence)
    if not finite.any():
        raise ValueError("RAS cache has no finite world points")
    keep = finite & (confidence >= np.percentile(confidence[finite], 35))
    pcd = trimesh.points.PointCloud(points[keep], colors=colors[keep])
    return dict(source_frames=frames, extrinsics=w2c, intrinsic=intrinsic, depths=depths,
                colors=colors, world_points=points, world_points_conf=confidence,
                point_cloud_data=pcd)
