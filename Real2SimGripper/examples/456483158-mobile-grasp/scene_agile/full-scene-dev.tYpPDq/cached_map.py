import os
from pathlib import Path
import numpy as np
import trimesh

def load_cached():
    with np.load(os.environ['RAS_FROZEN_MAP']) as f:
        points = f['points']
        color = f['rgb']
        confidence = f['confidence']
        ids = f['source_frames']
        ext = f['w2c']
        depth = f['depth']
        intr = f['K_mean']
    if ext.shape[1:] == (3, 4):
        ext = np.concatenate([ext, np.tile([0., 0., 0., 1.], (len(ext), 1, 1))], axis=1)
    if np.issubdtype(color.dtype, np.floating):
        color = (255*np.clip(color,0,1)).astype(np.uint8)
    valid = np.isfinite(points[:,::3,::3]).all(axis=-1)
    pcd = trimesh.points.PointCloud(points[:,::3,::3][valid], colors=color[:,::3,::3][valid])
    return dict(world_points=points, colors=color, world_points_conf=confidence,
                extrinsics=ext, depths=depth, intrinsic=intr, point_cloud_data=pcd,
                source_frames=ids)
