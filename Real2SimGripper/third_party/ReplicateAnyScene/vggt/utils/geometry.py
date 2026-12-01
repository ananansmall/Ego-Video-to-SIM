"""Shim onto the omega unprojection (same math as the base helper)."""
import numpy as np


def unproject_depth_map_to_point_map(depth_map, extrinsics, intrinsics):
    from src.vggt_omega_predict import unproject_depth_to_world_points
    depth_map = np.asarray(depth_map)
    extrinsics = np.asarray(extrinsics)
    intrinsics = np.asarray(intrinsics)
    if depth_map.ndim == 5:          # (1, S, H, W, 1) batched
        depth_map = depth_map[0]
    if extrinsics.ndim == 4:         # (1, S, 4, 4) batched
        extrinsics = extrinsics[0]
    if intrinsics.ndim == 3 and intrinsics.shape[0] == 1:
        intrinsics = intrinsics[0]
    return unproject_depth_to_world_points(depth_map, extrinsics[..., :3, :], intrinsics)
