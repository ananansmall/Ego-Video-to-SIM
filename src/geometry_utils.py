import numpy as np
import trimesh
import matplotlib
from scipy.spatial import Delaunay

def compute_surface_area_from_pointmap(pointmap, mask, max_triangle_size = 2e-4):
    """
    Compute the surface area of an object given its pointmap and mask using Delaunay triangulation.
    
    Args:
        pointmap: HxWx3 array where each element is a 3D coordinate (X, Y, Z).
        mask: HxW binary array where True indicates the object and False is background.
        max_triangle_size: Maximum allowed area for a triangle to be considered valid (to filter outliers).
    
    Returns:
        The computed surface area of the object.
    """
    H, W, _ = pointmap.shape
    
    # Extract points from pointmap based on the mask
    y_coords, x_coords = np.where(mask)
    if len(y_coords) < 3:
        return 0.0
    
    points_3d = pointmap[y_coords, x_coords]
    
    # Ensure there are at least 3 valid points
    if points_3d.shape[0] < 3:
        return 0.0
    
    pixel_coords = np.column_stack([x_coords, y_coords])

    try:
        tri = Delaunay(pixel_coords)
    except Exception as e:
        print(f"Delaunay triangulation failed: {e}")
        return 0.0
    
    simplices = tri.simplices
    triangles_3d = points_3d[simplices]
    
    # Calculate vectors AB and AC for each triangle
    AB = triangles_3d[:, 1] - triangles_3d[:, 0]
    AC = triangles_3d[:, 2] - triangles_3d[:, 0]

    # Calculate cross product and triangle areas
    cross_product = np.cross(AB, AC)
    triangle_areas = 0.5 * np.linalg.norm(cross_product, axis=1)
    
    # Filter out invalid triangles
    valid_triangle_mask = (triangle_areas > 0) & (triangle_areas < max_triangle_size)
    valid_areas = triangle_areas[valid_triangle_mask]
    
    total_area = np.sum(valid_areas)
    
    return total_area

def predictions_to_pcd(
    predictions,
    conf_thres=50.0,
    filter_by_frames="all",
    mask_black_bg=False,
    mask_white_bg=False,
    prediction_mode="Predicted Depthmap",
) -> trimesh.Scene:
    """
    Copied from vggt/visual_util.py
    """
    if not isinstance(predictions, dict):
        raise ValueError("predictions must be a dictionary")

    if conf_thres is None:
        conf_thres = 10.0

    selected_frame_idx = None
    if filter_by_frames != "all" and filter_by_frames != "All":
        try:
            # Extract the index part before the colon
            selected_frame_idx = int(filter_by_frames.split(":")[0])
        except (ValueError, IndexError):
            pass

    if "Pointmap" in prediction_mode:
        if "world_points" in predictions:
            pred_world_points = predictions["world_points"]  # No batch dimension to remove
            pred_world_points_conf = predictions.get("world_points_conf", np.ones_like(pred_world_points[..., 0]))
        else:
            pred_world_points = predictions["world_points_from_depth"]
            pred_world_points_conf = predictions.get("depth_conf", np.ones_like(pred_world_points[..., 0]))
    else:
        pred_world_points = predictions["world_points_from_depth"]
        pred_world_points_conf = predictions.get("depth_conf", np.ones_like(pred_world_points[..., 0]))

    # Get images from predictions
    images = predictions["images"]
    # Use extrinsic matrices instead of pred_extrinsic_list
    camera_matrices = predictions["extrinsic"]

    if selected_frame_idx is not None:
        pred_world_points = pred_world_points[selected_frame_idx][None]
        pred_world_points_conf = pred_world_points_conf[selected_frame_idx][None]
        images = images[selected_frame_idx][None]
        camera_matrices = camera_matrices[selected_frame_idx][None]

    vertices_3d = pred_world_points.reshape(-1, 3)
    # Handle different image formats - check if images need transposing
    if images.ndim == 4 and images.shape[1] == 3:  # NCHW format
        colors_rgb = np.transpose(images, (0, 2, 3, 1))
    else:  # Assume already in NHWC format
        colors_rgb = images
    colors_rgb = (colors_rgb.reshape(-1, 3) * 255).astype(np.uint8)

    conf = pred_world_points_conf.reshape(-1)
    # Convert percentage threshold to actual confidence value
    if conf_thres == 0.0:
        conf_threshold = 0.0
    else:
        conf_threshold = np.percentile(conf, conf_thres)

    conf_mask = (conf >= conf_threshold) & (conf > 1e-5)

    if mask_black_bg:
        black_bg_mask = colors_rgb.sum(axis=1) >= 16
        conf_mask = conf_mask & black_bg_mask

    if mask_white_bg:
        # Filter out white background pixels (RGB values close to white)
        # Consider pixels white if all RGB values are above 240
        white_bg_mask = ~((colors_rgb[:, 0] > 240) & (colors_rgb[:, 1] > 240) & (colors_rgb[:, 2] > 240))
        conf_mask = conf_mask & white_bg_mask

    vertices_3d = vertices_3d[conf_mask]
    colors_rgb = colors_rgb[conf_mask]

    if vertices_3d is None or np.asarray(vertices_3d).size == 0:
        vertices_3d = np.array([[1, 0, 0]])
        colors_rgb = np.array([[255, 255, 255]])
        scene_scale = 1
    else:
        # Calculate the 5th and 95th percentiles along each axis
        lower_percentile = np.percentile(vertices_3d, 5, axis=0)
        upper_percentile = np.percentile(vertices_3d, 95, axis=0)

        # Calculate the diagonal length of the percentile bounding box
        scene_scale = np.linalg.norm(upper_percentile - lower_percentile)

    colormap = matplotlib.colormaps.get_cmap("gist_rainbow")

    # Add point cloud data to the scene
    point_cloud_data = trimesh.PointCloud(vertices=vertices_3d, colors=colors_rgb)

    # Prepare 4x4 matrices for camera extrinsics
    num_cameras = len(camera_matrices)
    extrinsics_matrices = np.zeros((num_cameras, 4, 4))
    extrinsics_matrices[:, :3, :4] = camera_matrices
    extrinsics_matrices[:, 3, 3] = 1

    return point_cloud_data

def get_plane_info(pointmap, mask):
    '''
    Compute the plane parameters from a pointmap and binary mask using PCA.
    
    Args:
    - pointmap: HxWx3 numpy array where each element is a 3D coordinate (X, Y, Z).
    - mask: HxW binary numpy array where True indicates the object and False is background.
    Returns:
    - A dictionary
        {
            'normal': np.ndarray of shape (3,), the normal vector of the plane,
            'd': float, the distance from the plane to the origin,
            'area': float, the surface area of the plane,
            'centroid': np.ndarray of shape (3,), the centroid of the plane
            'mean_distance': float, the mean distance of points to the fitted plane
        }
    '''
    masked_points = pointmap[mask]  # shape (N, 3)
    centroid = np.mean(masked_points, axis=0)  # shape (3,)
    centered_points = masked_points - centroid
    cov_matrix = np.dot(centered_points.T, centered_points)
    try:
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    except Exception as e:
        return {
            'normal': np.array([0, 0, 1]),  # Default normal vector
            'd': -centroid[2],  # Distance from the plane to the origin
            'area': 0,  # Area based on the number of points
            'centroid': centroid,  # Centroid of the points
            'mean_distance': 1e6  # Large mean distance to indicate poor fit
        }
    min_eigenvalue_idx = np.argmin(eigenvalues)
    normal = eigenvectors[:, min_eigenvalue_idx]
    normal = -normal if normal[0] < 0 else normal
    normal = normal / np.linalg.norm(normal)  # Normalize the normal vector

    d = -np.dot(normal, centroid)
    distance_numerator = np.abs(np.dot(masked_points, normal) + d)
    distance_denominator = np.linalg.norm(normal)
    point_distances = distance_numerator / distance_denominator
    mean_distance = np.mean(point_distances)
    area = compute_surface_area_from_pointmap(pointmap, mask)

    return {
        'normal': normal,
        'd': d,
        'area': area,
        'centroid': centroid,
        'mean_distance': mean_distance
    }

def verify_floor_alignment(points, masks, R, t, camera_positions):
    """Check a proposed room frame against distinct floor views in relative units."""
    report = dict(status="unverified", frames=[], selected_mask_indices=[])
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    def stop(reason):
        report["reason"] = reason
        return R, t, report
    if (not np.isfinite(t).all() or not np.allclose(R @ R.T, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(R), 1.0)):
        return stop("invalid_rotation")
    sample = np.asarray(points)[:, ::12, ::12].reshape(-1, 3)
    sample = sample[np.isfinite(sample).all(axis=1)] @ R.T + t
    if len(sample) < 128:
        return stop("insufficient_scene_points")
    extent = float(np.linalg.norm(np.ptp(np.percentile(sample, [5, 95], axis=0), axis=0)))
    if extent < 1e-6:
        return stop("degenerate_scene")
    tol = .012 * extent
    required = max(3, int(np.ceil(.25 * len(points))))
    report.update(height_tolerance=tol, required_views=required, angle_limit_deg=5.)
    candidates = []
    for j, entry in enumerate(masks):
        i = int(entry["frame_id"])
        mask = np.asarray(entry["mask"]).squeeze() > 0
        if not 0 <= i < len(points) or mask.shape != points[i].shape[:2]:
            continue
        p = points[i][mask]
        p = p[np.isfinite(p).all(axis=1)]
        if len(p) < max(128, .005 * mask.size):
            continue
        size = len(p)
        p = p[::max(1, size // 2048)] @ R.T + t
        for _ in range(3):
            center = p.mean(axis=0)
            eig, axes = np.linalg.eigh(np.cov(p.T))
            n = axes[:, 0]
            if n[2] < 0:
                n = -n
            residual = np.abs((p-center) @ n)
            p = p[residual <= max(.1 * tol, np.quantile(residual, .85))]
        angle = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
        if angle > 5 or eig[1] < tol**2 or np.median(residual) > .25 * tol:
            continue
        candidates.append((i, j, size, center, n))
    if len({v[0] for v in candidates}) < required:
        return stop("insufficient_horizontal_floor_views")
    # Distance to each seed plane, not just center Z: the proposal can still tilt.
    groups = []
    for _, _, _, center, n in candidates:
        by_frame = {}
        for row in candidates:
            i, j, size, c, axis = row
            if abs((c-center) @ n) > tol or axis @ n < np.cos(np.radians(3)):
                continue
            if i not in by_frame or size > by_frame[i][2]:
                by_frame[i] = row
        if len(by_frame) < required:
            continue
        group = list(by_frame.values())
        normal = np.median([v[4] for v in group], axis=0)
        normal /= np.linalg.norm(normal)
        offset = float(np.median([v[3] @ normal for v in group]))
        below = float(np.mean(sample @ normal < offset - 2*tol))
        if below <= .05:
            groups.append((group, normal, offset, below))
    if not groups:
        return stop("no_consistent_low_floor")
    group, normal, offset, below = max(groups, key=lambda a: (len(a[0]), -a[3], -a[2]))
    keep = [v for v in group if abs(v[3] @ normal - offset) <= tol
            and v[4] @ normal >= np.cos(np.radians(3))]
    report.update(selected_mask_indices=[v[1] for v in keep], below_fraction=below,
                  pre_correction_offset=offset, correction_deg=float(np.degrees(np.arccos(
                      np.clip(normal[2], -1, 1)))))
    report["frames"] = [dict(frame=i, mask=j, height=float(c @ normal-offset),
                             angle_deg=float(np.degrees(np.arccos(np.clip(axis @ normal,-1,1)))),
                             selected=j in report["selected_mask_indices"])
                        for i,j,_,c,axis in candidates]
    if len(keep) < required:
        return stop("inconsistent_floor_views")
    if abs(offset) > 2 * tol:
        return stop("floor_origin_conflict")
    cameras = np.asarray(camera_positions) @ R.T + t
    if np.mean(cameras @ normal > offset + tol) < .9:
        return stop("camera_side_conflict")
    # Preserve room heading and rotate about the original world origin.
    x = np.array([1., 0., 0.]) - normal[0] * normal
    x /= np.linalg.norm(x)
    fix = np.stack([x, np.cross(normal, x), normal])
    report.update(status="geometry_consistent", views=len(keep))
    return fix @ R, fix @ t - np.array([0., 0., offset]), report


def align_to_room_coordinate_system(world_points, wall_masks, floor_masks, wall_mean_distance_thres=0.02, floor_mean_distance_thres=0.02, camera_positions=None):
    '''
    Align the scene to a room coordinate system based on the detected wall and floor masks.
    
    Args:
    - world_points: numpy array of shape (T, H, W, 3) representing the 3D coordinates of each pixel in each frame.
    - wall_masks: list of dictionaries containing 'frame_id' and 'mask' for detected walls.
    - floor_masks: list of dictionaries containing 'frame_id' and 'mask' for detected floors.
    
    Returns:
    - R: numpy array of shape (3, 3) representing the rotation matrix to align the scene to the room coordinate system.
    - t: numpy array of shape (3,) representing the translation vector to align the scene to the room coordinate system.
    - info: dict, 诊断信息 (失败时含 'reason')。与 Stage2/3/4 的返回签名保持一致,
      使降级链每一级的成败原因都能落盘到 coordinate_alignment.json 的 method_detail。
    '''
    wall_plane_infos = []
    floor_plane_infos = []
    for wall_mask in wall_masks:
        frame_id = wall_mask['frame_id']
        mask = wall_mask['mask']
        pointmap = world_points[frame_id]  # shape (H, W, 3)
        plane_info = get_plane_info(pointmap, mask)
        if plane_info['mean_distance'] < wall_mean_distance_thres:
            wall_plane_infos.append(plane_info)
    for floor_mask in floor_masks:
        frame_id = floor_mask['frame_id']
        mask = floor_mask['mask']
        pointmap = world_points[frame_id]  # shape (H, W, 3)
        plane_info = get_plane_info(pointmap, mask)
        if plane_info['mean_distance'] < floor_mean_distance_thres:
            floor_plane_infos.append(plane_info)
    # 累积诊断信息。原先本函数只返回 (R, t), 导致 40 个 stage1_strict 场景的
    # coordinate_alignment.json 里 method_detail 永远是空的 —— "为什么这一级
    # 判成功、选中的是哪个平面"完全不可追溯。Stage2/3/4 都有 info, 这里补齐。
    align_info = {
        'method': 'floor+wall',
        'n_wall_masks': len(wall_masks),
        'n_floor_masks': len(floor_masks),
        'n_wall_planes': len(wall_plane_infos),
        'n_floor_planes': len(floor_plane_infos),
    }
    if len(floor_plane_infos) == 0:
        align_info['reason'] = 'no_valid_floor_plane'
        return np.eye(3), np.zeros(3), align_info
    # choose the floor plane with the largest area and normal vector close to mean floor normal vector (in case wrong floor segmentation)
    mean_floor_normal = np.mean([info['normal'] for info in floor_plane_infos], axis=0)
    mean_floor_normal = mean_floor_normal / np.linalg.norm(mean_floor_normal)
    # 法向分歧度: 判据 ① 只检查"各帧平面彼此一致", 不检查"这个平面是不是地面"。
    # 记下实际分歧度, 便于事后分辨"自洽的错平面"。
    _dev = [np.degrees(np.arccos(min(1.0, abs(float(np.dot(i['normal'], mean_floor_normal))))))
            for i in floor_plane_infos]
    align_info['normal_spread_deg'] = float(max(_dev)) if _dev else float('nan')
    vaild_floor_plane_infos = [info for info in floor_plane_infos if abs(np.dot(info['normal'], mean_floor_normal)) > np.cos(np.radians(30))]
    align_info['n_consistent_floor_planes'] = len(vaild_floor_plane_infos)
    if len(vaild_floor_plane_infos) == 0:
        # 各帧 floor 平面法向分歧过大 (>30°), 无法一致对齐 → 返回单位阵表示失败,
        # 让 run_stage2 回退到 Stage2-relaxed / VLM / large_plane / GeoCalib 兜底链
        align_info['reason'] = 'no_consistent_floor_normal'
        return np.eye(3), np.zeros(3), align_info
    floor_plane_info = max(vaild_floor_plane_infos, key=lambda x: x['area'])
    floor_normal = floor_plane_info['normal']
    align_info['floor_area'] = float(floor_plane_info['area'])
    align_info['floor_mean_distance'] = float(floor_plane_info['mean_distance'])
    align_info['floor_centroid'] = [float(v) for v in floor_plane_info['centroid']]
    align_info['selected_floor_normal'] = [float(v) for v in floor_normal]
    all_points = world_points.reshape(-1, 3)
    floor_normal, camera_side_orientation = _orient_floor_normal_by_camera(
        floor_normal, floor_plane_info['centroid'], all_points, camera_positions
    )
    floor_sign_source = 'camera_side' if camera_side_orientation['reliable'] else 'wall_centroid_pending'
    # choose the wall plane with the largest area and orthogonal (within 5 degrees) to the floor
    orthogonal_wall_plane_infos = [info for info in wall_plane_infos if abs(np.dot(info['normal'], floor_normal)) < np.cos(np.radians(85))]
    align_info['n_orthogonal_walls'] = len(orthogonal_wall_plane_infos)
    if len(orthogonal_wall_plane_infos) == 0:
        align_info['reason'] = 'no_orthogonal_wall'
        return np.eye(3), np.zeros(3), align_info
    wall_plane_info = max(orthogonal_wall_plane_infos, key=lambda x: x['area'])
    wall_normal_1 = wall_plane_info['normal']
    # Camera-side wins when reliable; use wall centroid only when camera evidence is ambiguous.
    floor_to_wall_vector = wall_plane_info['centroid'] - floor_plane_info['centroid']
    wall_signed_height = float(np.dot(floor_to_wall_vector, floor_normal))
    if not camera_side_orientation['reliable']:
        sign_tolerance = float(camera_side_orientation['signed_height_tolerance'])
        if wall_signed_height < -sign_tolerance:
            floor_normal = -floor_normal
            floor_sign_source = 'wall_centroid'
        elif abs(wall_signed_height) <= sign_tolerance:
            floor_sign_source = 'raw_plane_sign_wall_ambiguous'
        else:
            floor_sign_source = 'wall_centroid'
    # get the third axis by cross product and refine the wall normal by cross product to ensure orthogonality
    wall_normal_2 = np.cross(floor_normal, wall_normal_1)
    wall_normal_2 = wall_normal_2 / np.linalg.norm(wall_normal_2)
    wall_normal_1 = np.cross(wall_normal_2, floor_normal)
    wall_normal_1 = wall_normal_1 / np.linalg.norm(wall_normal_1)
    R = np.stack([wall_normal_1, wall_normal_2, floor_normal], axis=0)
    # use the floor plane to determine the translation, set the floor plane to be at z=0
    floor_centroid = floor_plane_info['centroid']
    rotated_floor_centroid = floor_centroid @ R.T
    current_floor_z = rotated_floor_centroid[2]
    t = np.zeros(3)
    t[2] = -current_floor_z
    # set the origin to the center of the scene bbox
    all_points = world_points.reshape(-1, 3)
    rotated_points = all_points @ R.T
    min_coords = np.min(rotated_points, axis=0)
    max_coords = np.max(rotated_points, axis=0)
    center = (min_coords + max_coords) / 2
    t[:2] = -center[:2]

    align_info['wall_area'] = float(wall_plane_info['area'])
    # floor_normal 可能在上面的 floor_to_wall 判据里被翻转过 (L286-287), 记最终值
    align_info['floor_normal_final'] = [float(v) for v in floor_normal]
    align_info['floor_normal_sign_source'] = floor_sign_source
    align_info['camera_side_orientation'] = camera_side_orientation
    align_info['wall_centroid_signed_height_before_fallback'] = wall_signed_height
    # 仅记录, 不参与判定 —— R[2,2]=floor_normal[2] 只在"VGGT world 是 z-up"
    # 时才有意义, 而实测 46 个场景 |R[2,2]| 中位数 0.42 (最小 0.047) 却对齐良好。
    align_info['R22_not_a_metric'] = abs(float(R[2, 2]))
    return R, t, align_info


def _estimate_floor_centroid(all_points, floor_normal, bottom_percentile=10):
    """用 floor_normal 方向上最低的 N% 点的质心近似 floor_centroid.

    比用整个点云质心更准确, 因为 floor 在场景底部.
    """
    projections = all_points @ floor_normal
    threshold = np.percentile(projections, bottom_percentile)
    bottom_mask = projections <= threshold
    return np.mean(all_points[bottom_mask], axis=0)


def _orientation_scale_sample(all_points, max_samples=100000):
    """Deterministic bounded sample used only for scale/tolerance diagnostics."""
    points = np.asarray(all_points).reshape(-1, 3)
    if len(points) > max_samples:
        indices = np.linspace(0, len(points) - 1, max_samples, dtype=np.int64)
        points = points[indices]
    points = np.asarray(points, dtype=np.float64)
    return points[np.all(np.isfinite(points), axis=1)]

def _orient_floor_normal_by_camera(floor_normal, floor_centroid, all_points, camera_positions=None):
    """Orient an explicitly selected support/floor plane toward reliable cameras."""
    pts = _orientation_scale_sample(all_points)
    if len(pts) >= 2:
        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        robust_extent = float(np.linalg.norm(hi - lo))
    else:
        robust_extent = 0.0
    tolerance = max(1e-6, 0.01 * robust_extent)
    normal = np.asarray(floor_normal, dtype=float).reshape(3)
    norm = float(np.linalg.norm(normal))
    meta = {
        'reliable': False,
        'reason': 'camera_positions_missing',
        'camera_count': 0,
        'robust_scene_extent': robust_extent,
        'signed_height_tolerance': float(tolerance),
        'median_signed_height_before': None,
        'positive_fraction_before': None,
        'negative_fraction_before': None,
        'within_tolerance_fraction': None,
        'same_side_fraction_beyond_tolerance': None,
        'sign_flipped': False,
    }
    if not np.isfinite(norm) or norm <= 1e-12:
        meta['reason'] = 'invalid_floor_normal'
        return normal, meta
    normal = normal / norm
    cams = np.asarray(camera_positions, dtype=float).reshape(-1, 3) if camera_positions is not None else np.empty((0, 3))
    cams = cams[np.all(np.isfinite(cams), axis=1)]
    meta['camera_count'] = int(len(cams))
    if len(cams) == 0:
        return normal, meta
    center = np.asarray(floor_centroid, dtype=float).reshape(3)
    if not np.all(np.isfinite(center)):
        meta['reason'] = 'invalid_floor_centroid'
        return normal, meta
    heights = (cams - center) @ normal
    med = float(np.median(heights))
    positive = heights > tolerance
    negative = heights < -tolerance
    near = ~(positive | negative)
    positive_fraction = float(np.mean(positive))
    negative_fraction = float(np.mean(negative))
    active_fraction = float(np.mean(~near))
    same_side_fraction = max(positive_fraction, negative_fraction)
    reliable = abs(med) > tolerance and active_fraction >= 0.80 and same_side_fraction >= 0.80
    meta.update({
        'reason': 'camera_side_consensus' if reliable else 'camera_side_ambiguous',
        'reliable': bool(reliable),
        'median_signed_height_before': med,
        'positive_fraction_before': positive_fraction,
        'negative_fraction_before': negative_fraction,
        'within_tolerance_fraction': float(np.mean(near)),
        'same_side_fraction_beyond_tolerance': same_side_fraction,
        'median_abs_height_over_tolerance': float(abs(med) / tolerance),
    })
    if reliable and med < 0:
        normal = -normal
        meta['sign_flipped'] = True
    return normal, meta

def _orient_support_plane_normal(floor_normal, floor_centroid, all_points, camera_positions=None, return_info=False):
    """Camera-first sign choice for semantic floor/support masks; scale-aware fallback."""
    normal, info = _orient_floor_normal_by_camera(
        floor_normal, floor_centroid, all_points, camera_positions
    )
    source = 'camera_side' if info['reliable'] else 'unresolved'
    centroid_signed_height = None
    if not info['reliable']:
        pts = _orientation_scale_sample(all_points)
        center = np.asarray(floor_centroid, dtype=float).reshape(3)
        if len(pts) and np.all(np.isfinite(center)):
            centroid = np.mean(pts, axis=0)
            centroid_signed_height = float(np.dot(centroid - center, normal))
            tolerance = float(info['signed_height_tolerance'])
            if abs(centroid_signed_height) > tolerance:
                if centroid_signed_height < 0:
                    normal = -normal
                source = 'pointcloud_centroid'
            else:
                source = 'unresolved_below_scale_tolerance'
    info = dict(info)
    info['orientation_source'] = source
    info['pointcloud_centroid_signed_height'] = centroid_signed_height
    if return_info:
        return normal, info
    return normal

def _orient_floor_normal(floor_normal, floor_centroid, all_points, camera_positions=None):
    """确保 floor_normal 朝上 (朝向场景上方).

    优先用点云质心判断 (floor 在底部, 场景质心在上方);
    当 floor_centroid ≈ all_centroid (如 GeoCalib 阶段用 bottom-percentile 仍可能接近) 时,
    用相机位置作为 "上方" 参考 (相机总在 floor 上方).
    """
    all_centroid = np.mean(all_points, axis=0)
    diff = all_centroid - floor_centroid
    if np.linalg.norm(diff) > 1e-6:
        if np.dot(diff, floor_normal) < 0:
            return -floor_normal
    elif camera_positions is not None:
        mean_cam = np.mean(camera_positions, axis=0)
        if np.dot(mean_cam - floor_centroid, floor_normal) < 0:
            return -floor_normal
    return floor_normal


def _build_R_t_from_floor(world_points, floor_normal, floor_centroid, wall_normal_1=None):
    """
    给定 floor 平面法线和质心, 构造 R, t.
    如果提供 wall_normal_1, 用它确定水平方向; 否则用点云 PCA.
    """
    floor_normal = floor_normal / np.linalg.norm(floor_normal)

    if wall_normal_1 is not None:
        wall_normal_1 = wall_normal_1 / np.linalg.norm(wall_normal_1)
        wall_normal_1 = wall_normal_1 - np.dot(wall_normal_1, floor_normal) * floor_normal
        wall_normal_1 = wall_normal_1 / np.linalg.norm(wall_normal_1)
    else:
        all_points_flat = world_points.reshape(-1, 3)
        centered = all_points_flat - np.mean(all_points_flat, axis=0)
        cov = np.dot(centered.T, centered)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        wall_normal_1 = eigenvectors[:, -1]
        wall_normal_1 = wall_normal_1 - np.dot(wall_normal_1, floor_normal) * floor_normal
        wall_normal_1 = wall_normal_1 / np.linalg.norm(wall_normal_1)

    wall_normal_2 = np.cross(floor_normal, wall_normal_1)
    wall_normal_2 = wall_normal_2 / np.linalg.norm(wall_normal_2)
    wall_normal_1 = np.cross(wall_normal_2, floor_normal)
    wall_normal_1 = wall_normal_1 / np.linalg.norm(wall_normal_1)

    R = np.stack([wall_normal_1, wall_normal_2, floor_normal], axis=0)

    rotated_floor_centroid = floor_centroid @ R.T
    t = np.zeros(3)
    t[2] = -rotated_floor_centroid[2]
    all_points = world_points.reshape(-1, 3)
    rotated_points = all_points @ R.T
    min_coords = np.min(rotated_points, axis=0)
    max_coords = np.max(rotated_points, axis=0)
    center = (min_coords + max_coords) / 2
    t[:2] = -center[:2]

    return R, t


def align_via_objects(world_points, wall_masks, floor_masks,
                      wall_mean_distance_thres=0.05,
                      floor_mean_distance_thres=0.05,
                      orthogonal_threshold_deg=80,
                      floor_area_min=0.5,
                      camera_positions=None):
    '''
    阶段2: 放宽阈值 + 只用floor平面建立坐标系.

    与 align_to_room_coordinate_system 的区别:
      1. 放宽 mean_distance 阈值 (0.02 → 0.05)
      2. 放宽正交条件 (85° → 80°)
      3. 如果没有正交wall, 只用floor平面 + 点云PCA确定水平方向
      4. 地板候选面积过小时放弃 (见下)

    floor_area_min: 地板候选的最小面积 (m²)。
      过小的地板mask 拟合出的法向不可靠, 会把整个场景转歪。
      实测 151_C7_Plate 的 floor_area=0.319, 旋转后 13/29 个物体
      深埋地下 (-0.12 ~ -1.51m); 而其余 floor+pca 成功的场景
      (002/bottle/egodex_30) 面积都在 1.479 ~ 2.268。
      0.5 取在两者之间, 远低于正常下限、远高于失败值。

    Returns:
      (R, t, info_dict): 成功
      (np.eye(3), np.zeros(3), info_dict): 失败
    '''
    wall_plane_infos = []
    floor_plane_infos = []
    for wall_mask in wall_masks:
        frame_id = wall_mask['frame_id']
        mask = wall_mask['mask']
        pointmap = world_points[frame_id]
        plane_info = get_plane_info(pointmap, mask)
        if plane_info['mean_distance'] < wall_mean_distance_thres:
            wall_plane_infos.append(plane_info)
    for floor_mask in floor_masks:
        frame_id = floor_mask['frame_id']
        mask = floor_mask['mask']
        pointmap = world_points[frame_id]
        plane_info = get_plane_info(pointmap, mask)
        if plane_info['mean_distance'] < floor_mean_distance_thres:
            floor_plane_infos.append(plane_info)

    if len(floor_plane_infos) == 0:
        return np.eye(3), np.zeros(3), {'reason': 'no_valid_floor', 'n_floor': len(floor_masks), 'n_wall': len(wall_masks)}

    mean_floor_normal = np.mean([info['normal'] for info in floor_plane_infos], axis=0)
    mean_floor_normal = mean_floor_normal / np.linalg.norm(mean_floor_normal)
    valid_floor_plane_infos = [info for info in floor_plane_infos
                               if abs(np.dot(info['normal'], mean_floor_normal)) > np.cos(np.radians(30))]
    if len(valid_floor_plane_infos) == 0:
        return np.eye(3), np.zeros(3), {'reason': 'no_consistent_floor', 'n_floor': len(floor_masks)}
    floor_plane_info = max(valid_floor_plane_infos, key=lambda x: x['area'])
    floor_normal = floor_plane_info['normal']
    floor_centroid = floor_plane_info['centroid']

    # 地板 mask 面积过小时, 平面拟合的法向不可靠: 少量点无法约束法线,
    # 拟合结果会偏向点云自身的噪声方向。此时整体旋转会把场景转歪,
    # 表现为部分物体深埋地下、部分精确贴地。
    # 直接放弃本级, 让mainv3 降级到 Stage3(large_plane) —— 那条路径用
    # SAM3 大平面mask, 对"报纸铺满台面"这类场景反而更适配。
    # 注意不能改成"跳过该候选取次大": 次大候选同源, 同样不可靠。
    if floor_plane_info['area'] < floor_area_min:
        return np.eye(3), np.zeros(3), {
            'reason': 'floor_area_too_small',
            'floor_area': float(floor_plane_info['area']),
            'floor_area_min': float(floor_area_min),
            'n_floor_valid': len(floor_plane_infos),
        }

    all_points = world_points.reshape(-1, 3)
    floor_normal, orientation_info = _orient_support_plane_normal(
        floor_normal, floor_centroid, all_points, camera_positions, return_info=True
    )

    orthogonal_wall_plane_infos = [info for info in wall_plane_infos
                                   if abs(np.dot(info['normal'], floor_normal)) < np.cos(np.radians(orthogonal_threshold_deg))]

    if len(orthogonal_wall_plane_infos) > 0:
        wall_plane_info = max(orthogonal_wall_plane_infos, key=lambda x: x['area'])
        wall_normal_1 = wall_plane_info['normal']
        method = 'floor+wall'
    else:
        wall_normal_1 = None
        method = 'floor+pca'

    R, t = _build_R_t_from_floor(world_points, floor_normal, floor_centroid, wall_normal_1)

    return R, t, {
        'method': method,
        'floor_area': float(floor_plane_info['area']),
        'floor_mean_distance': float(floor_plane_info['mean_distance']),
        'n_floor_valid': len(floor_plane_infos),
        'n_wall_orthogonal': len(orthogonal_wall_plane_infos),
        'floor_normal_orientation': orientation_info,
    }


def align_via_large_plane(world_points, large_plane_masks, colors=None, sam3_image_model=None,
                          vlm_model=None, vlm_processor=None, floor_mean_distance_thres=0.05,
                          camera_positions=None):
    '''
    阶段3: 用SAM3大平面mask拟合floor平面.

    增强版: 如果提供了 VLM 模型, 先用场景类型识别来选择更有针对性的 prompt.

    Args:
      world_points: (T, H, W, 3)
      large_plane_masks: list of dicts with 'frame_id' and 'mask'
      colors: (S, H, W, 3) RGB 图像 (可选, 用于 VLM 场景类型识别)
      sam3_image_model: SAM3 image model (可选, 用于 VLM 辅助分割)
      vlm_model: VLM 模型 (可选, 用于场景类型识别)
      vlm_processor: VLM processor (可选)
      floor_mean_distance_thres: 平面拟合 mean_distance 阈值

    Returns:
      (R, t, info_dict): 成功
      (np.eye(3), np.zeros(3), info_dict): 失败
    '''
    # 如果没有 large_plane_masks 但有 VLM, 尝试用 VLM 辅助分割
    enhanced_masks = list(large_plane_masks) if large_plane_masks else []
    scene_info = {}
    if len(enhanced_masks) == 0 and colors is not None and sam3_image_model is not None and vlm_model is not None:
        from src.object_segmentation import segment_large_flat_surfaces
        print("   大平面 mask 为空, 尝试 VLM 增强的大平面分割...", flush=True)
        enhanced_masks = segment_large_flat_surfaces(
            colors, sam3_image_model,
            vlm_model=vlm_model, vlm_processor=vlm_processor,
            min_mask_area=5000, sample_frame_for_vlm=0
        )
        scene_info['enhanced_from_vlm'] = True

    if len(enhanced_masks) == 0:
        return np.eye(3), np.zeros(3), {
            'reason': 'no_large_plane',
            'n_masks': len(large_plane_masks),
            'n_enhanced': len(enhanced_masks),
        }

    plane_infos = []
    for pm in enhanced_masks:
        frame_id = pm['frame_id']
        mask = pm['mask']
        pointmap = world_points[frame_id]
        info = get_plane_info(pointmap, mask)
        if info['mean_distance'] < floor_mean_distance_thres and info['area'] > 0:
            plane_infos.append(info)

    if len(plane_infos) == 0:
        info_dict = {'reason': 'no_valid_plane', 'n_masks': len(enhanced_masks)}
        info_dict.update(scene_info)
        return np.eye(3), np.zeros(3), info_dict

    floor_plane_info = max(plane_infos, key=lambda x: x['area'])
    floor_normal = floor_plane_info['normal']
    floor_centroid = floor_plane_info['centroid']

    all_points = world_points.reshape(-1, 3)
    floor_normal, orientation_info = _orient_support_plane_normal(
        floor_normal, floor_centroid, all_points, camera_positions, return_info=True
    )

    R, t = _build_R_t_from_floor(world_points, floor_normal, floor_centroid, wall_normal_1=None)

    result_info = {
        'method': 'large_plane+pca',
        'floor_area': float(floor_plane_info['area']),
        'floor_mean_distance': float(floor_plane_info['mean_distance']),
        'n_planes': len(plane_infos),
        'floor_normal_orientation': orientation_info,
    }
    result_info.update(scene_info)
    return R, t, result_info


def align_via_vlm_floor_points(world_points, images, sam3_image_model,
                               vlm_model, vlm_processor,
                               num_sample_frames=4,
                               floor_mean_distance_thres=0.05,
                               camera_positions=None):
    """
    阶段2.5: VLM识别地面参考点 + SAM3 box prompt分割 + 平面拟合.

    SAM3的Sam3Processor没有point prompt, 因此:
      1. 用VLM从采样帧中识别地面代表性点 (归一化坐标)
      2. 围绕每个点构造小box, 调用SAM3 add_geometric_prompt生成mask
      3. 用mask拟合floor平面, 建立坐标系

    Args:
        world_points: (T, H, W, 3)
        images: (T, H, W, 3) uint8 RGB
        sam3_image_model: SAM3 image processor (已加载)
        vlm_model: VLM模型 (已加载)
        vlm_processor: VLM processor (已加载)
        num_sample_frames: 采样多少帧进行VLM检测 (默认4)
        floor_mean_distance_thres: 平面拟合mean_distance阈值

    Returns:
        (R, t, info_dict): 成功或失败
    """
    from src.object_segmentation import (
        detect_floor_reference_points_with_vlm,
        segment_floor_with_box_prompts,
    )

    T = images.shape[0]
    if num_sample_frames is not None and T > num_sample_frames:
        indices = np.round(np.linspace(0, T - 1, num_sample_frames)).astype(int)
    else:
        indices = np.arange(T)

    reference_points_per_frame = {}
    for idx in indices:
        points = detect_floor_reference_points_with_vlm(
            images[idx], vlm_model, vlm_processor, num_points=4
        )
        if points:
            reference_points_per_frame[int(idx)] = points

    if len(reference_points_per_frame) == 0:
        return np.eye(3), np.zeros(3), {
            'reason': 'vlm_no_floor_points',
            'n_sampled_frames': len(indices),
        }

    floor_masks = segment_floor_with_box_prompts(
        images, sam3_image_model, reference_points_per_frame, box_size=0.05
    )

    if len(floor_masks) == 0:
        return np.eye(3), np.zeros(3), {
            'reason': 'sam3_no_floor_masks',
            'n_vlm_points': sum(len(v) for v in reference_points_per_frame.values()),
        }

    # 用现有 align_via_objects 的逻辑拟合平面 (去掉wall, 只用floor)
    # 这里复用 get_plane_info + _build_R_t_from_floor
    plane_infos = []
    for fm in floor_masks:
        frame_id = fm['frame_id']
        mask = fm['mask']
        pointmap = world_points[frame_id]
        info = get_plane_info(pointmap, mask)
        if info['mean_distance'] < floor_mean_distance_thres and info['area'] > 0:
            plane_infos.append(info)

    if len(plane_infos) == 0:
        return np.eye(3), np.zeros(3), {
            'reason': 'no_valid_floor_plane',
            'n_sam3_masks': len(floor_masks),
        }

    # 选最大面积的floor平面
    floor_plane_info = max(plane_infos, key=lambda x: x['area'])
    floor_normal = floor_plane_info['normal']
    floor_centroid = floor_plane_info['centroid']

    all_points = world_points.reshape(-1, 3)
    floor_normal, orientation_info = _orient_support_plane_normal(
        floor_normal, floor_centroid, all_points, camera_positions, return_info=True
    )

    R, t = _build_R_t_from_floor(world_points, floor_normal, floor_centroid, wall_normal_1=None)

    return R, t, {
        'method': 'vlm_floor_points+sam3_box',
        'floor_area': float(floor_plane_info['area']),
        'floor_mean_distance': float(floor_plane_info['mean_distance']),
        'n_vlm_frames': len(reference_points_per_frame),
        'n_sam3_masks': len(floor_masks),
        'n_valid_planes': len(plane_infos),
        'floor_normal_orientation': orientation_info,
    }


def _gravity_consistency_quality(gravity_world, inlier_mask=None, confidences=None,
                                 max_angle_deg=15.0, min_inlier_ratio=0.5):
    '''
    评价 GeoCalib 重力估计的自洽性, 决定这条对齐结果可不可信。

    为什么不用 |R[2,2]| (= floor_normal[2]): 那个判据要求 VGGT 的 world 坐标系
    是 z-up, 但实测每个场景的 up 轴都不同 —— 全库 46 个场景 |R[2,2]| 中位数只有
    0.42, 仅 3 个 > 0.9, 最极端的 egodex_28 是 0.047 (与 z 轴夹角 87.3°), 而该
    场景对齐后 floor 物体贴合偏差中位数仅 5.3cm。它衡量的是坐标惯例, 不是对错。

    这里改用"重力是同一个物理量、与相机姿态无关"这一事实: 各帧相机系重力经
    R_w2c.T 转到世界系后必须指向同一方向。离散度大 = GeoCalib 估计不稳, 或
    VGGT 外参不自洽, 两种情况都该拒绝这条结果。

    Args:
        gravity_world: (N,3) 各帧重力方向 (世界系, 指向 DOWN)
        inlier_mask: (N,) bool, MAD 剔除后保留的帧; None 表示全部保留
        confidences: (N,) 各帧置信度; None 表示不统计
        max_angle_deg: 中位夹角上限
        min_inlier_ratio: 内点帧占比下限
    Returns:
        (ok: bool, quality: dict, reason: str)
    '''
    g = np.asarray(gravity_world, dtype=float).reshape(-1, 3)
    n_valid = int(g.shape[0])

    def _empty(reason):
        return False, {
            "n_frames_valid": n_valid, "n_inliers": 0, "inlier_ratio": 0.0,
            "median_angle_deg": float("nan"), "mean_confidence": 0.0,
        }, reason

    if n_valid == 0:
        return _empty("geocalib_no_frames")

    norms = np.linalg.norm(g, axis=1)
    if not np.all(norms > 1e-12):
        return _empty("geocalib_zero_gravity_vector")
    g_unit = g / norms[:, None]

    # 球面均值方向 (不加权), 与 align_via_geocalib 内部的 mean_vec 口径一致
    mean_dir = g_unit.mean(axis=0)
    mn = np.linalg.norm(mean_dir)
    if mn < 1e-12:
        return _empty("geocalib_antipodal_gravity")
    mean_dir = mean_dir / mn

    cos = np.clip(g_unit @ mean_dir, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos))

    if inlier_mask is None:
        mask = np.ones(n_valid, dtype=bool)
    else:
        mask = np.asarray(inlier_mask, dtype=bool).reshape(-1)
        if mask.size != n_valid:
            return _empty("geocalib_mask_shape_mismatch")

    n_in = int(mask.sum())
    inlier_ratio = n_in / max(n_valid, 1)
    # 用中位数而非均值: 单个离群帧不该主导"一致性"判断
    median_angle = float(np.median(angles_deg))
    if confidences is None:
        mean_conf = 0.0
    else:
        conf = np.asarray(confidences, dtype=float).reshape(-1)
        mean_conf = float(conf.mean()) if conf.size else 0.0

    quality = {
        "n_frames_valid": n_valid,
        "n_inliers": n_in,
        "inlier_ratio": inlier_ratio,
        "median_angle_deg": median_angle,
        "mean_confidence": mean_conf,
    }

    if n_in == 0:
        return False, quality, "geocalib_all_outliers"
    if not np.isfinite(median_angle):
        return False, quality, "geocalib_no_angle"
    if median_angle > max_angle_deg:
        return False, quality, (f"geocalib_inconsistent_gravity "
                                f"median_angle={median_angle:.1f}deg > {max_angle_deg}")
    if inlier_ratio < min_inlier_ratio:
        return False, quality, (f"geocalib_low_inlier_ratio "
                                f"{inlier_ratio:.2f} < {min_inlier_ratio}")
    return True, quality, ""


def align_via_geocalib(images, world_points, extrinsics, max_frames=30, mad_threshold=3.0,
                       quality_threshold=0.3, max_gravity_angle_deg=15.0,
                       min_inlier_ratio=0.5, cached_per_frame=None):
    '''
    阶段4: 用 GeoCalib 从图像估计重力方向, 构造坐标系对齐.

    关键修复: GeoCalib 返回的 gravity 是相机坐标系下的向量, 必须用 extrinsics
    变换到世界坐标系后才能作为 floor_normal. 原代码直接用相机坐标系 gravity.

    注意: 原注释据此推出"变换后 R[2,2] 应接近 ±1, 偏小即 bug (如 scene15 的
    R[2,2]=0.2259)"—— 这个推论不成立。R[2,2] = floor_normal[2] 只在"VGGT 的
    world 坐标系是 z-up"时才有意义, 而实测 VGGT 每个场景的 up 轴都不同:
    全库 46 个场景 |R[2,2]| 中位数仅 0.42, 仅 3 个 > 0.9, 最极端的 egodex_28
    是 0.047 (floor_normal 与 z 轴夹角 87.3°), 但该场景 floor 物体贴合偏差
    中位数只有 5.3cm —— 对齐本身是好的。见下方质量判据处的详细说明。

    流程:
      1. 对每帧图像运行 GeoCalib → 得到 gravity 向量 (相机坐标系, 指向 UP)
      2. 用 extrinsics 将每帧 gravity 从相机坐标变换到世界坐标
      3. 置信度加权的球面平均 + MAD 异常值剔除 → 世界坐标系下的 gravity
      4. floor_normal = gravity (UP), 用 bottom-percentile 估计 floor_centroid
      5. 构造 R, t; 用"重力估计的自洽性"判定质量 (不再用 |R[2,2]|)

    Args:
      images: numpy array of shape (S, H, W, 3), uint8 RGB
      world_points: (T, H, W, 3)
      extrinsics: (N, 4, 4) or (N, 3, 4) w2c 外参, 与 images 帧数对应
      max_frames: 最多处理多少帧 (GeoCalib 推理较慢, 默认30帧)
      mad_threshold: MAD 异常值剔除阈值 (默认3.0)
      quality_threshold: [已废弃, 仅为兼容旧调用保留] 旧判据 |R[2,2]| 的阈值。
          该判据假设 VGGT world 是 z-up, 已被证伪, 不再参与判定。
      max_gravity_angle_deg: 新判据。各帧重力方向转到世界系后的离散度
          (中位夹角) 超过该角度即判定不可信 (默认15°)
      min_inlier_ratio: 新判据。MAD 剔除后的内点帧占比下限 (默认0.5)
      cached_per_frame: 可选的已缓存GeoCalib逐帧记录，必须含UP方向的grav_world和真实confidence；
          提供时只重放球面平均/质量判定，不加载GeoCalib模型。

    Returns:
      (R, t, info_dict): 成功
      (np.eye(3), np.zeros(3), info_dict): 失败
    '''
    try:
        import torch
    except ImportError:
        return np.eye(3), np.zeros(3), {
            'reason': 'geocalib_not_installed' if cached_per_frame is None else 'torch_not_installed'
        }

    model = None
    device = "cpu"
    if cached_per_frame is None:
        try:
            from geocalib import GeoCalib
        except ImportError:
            return np.eye(3), np.zeros(3), {'reason': 'geocalib_not_installed'}
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            model = GeoCalib(weights="pinhole").to(device)
            model.eval()
        except Exception as e:
            return np.eye(3), np.zeros(3), {'reason': f'geocalib_load_failed: {e}'}

    gravity_world_vecs = []  # 世界坐标系下的 UP 向量
    confidences = []
    per_frame_info = []
    if cached_per_frame is not None:
        records = list(cached_per_frame)
        n_attempted = len(records)
        for record in records:
            try:
                if not isinstance(record, dict):
                    raise ValueError('cached frame record must be an object')
                if record.get('error'):
                    per_frame_info.append({
                        'frame_id': record.get('frame_id'),
                        'source_frame_index': record.get('source_frame_index'),
                        'error': str(record['error']),
                        'source': 'cached_per_frame',
                    })
                    continue
                grav_world = np.asarray(record.get('grav_world'), dtype=np.float64).reshape(-1)
                if grav_world.shape != (3,) or not np.isfinite(grav_world).all():
                    raise ValueError('cached grav_world must be a finite 3-vector')
                norm = float(np.linalg.norm(grav_world))
                if norm <= 1e-8:
                    raise ValueError('cached grav_world has zero norm')
                grav_world = grav_world / norm
                conf = float(record['confidence'])
                if not np.isfinite(conf) or conf < 0:
                    raise ValueError('cached confidence must be finite and nonnegative')
                gravity_world_vecs.append(grav_world)
                confidences.append(conf)
                per_frame_info.append({
                    'frame_id': int(record.get('frame_id', len(per_frame_info))),
                    'source_frame_index': record.get('source_frame_index'),
                    'grav_cam': record.get('grav_cam'),
                    'grav_world': grav_world.tolist(),
                    'confidence': conf,
                    'source': 'cached_per_frame',
                })
            except Exception as e:
                per_frame_info.append({
                    'frame_id': record.get('frame_id') if isinstance(record, dict) else None,
                    'source_frame_index': record.get('source_frame_index') if isinstance(record, dict) else None,
                    'error': str(e),
                    'source': 'cached_per_frame',
                })
    else:
        S = images.shape[0]
        if max_frames is not None and S > max_frames:
            indices = np.round(np.linspace(0, S - 1, max_frames)).astype(int)
        else:
            indices = np.arange(S)
        n_attempted = len(indices)
        with torch.no_grad():
            for idx in indices:
                img = images[idx]
                img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
                img_tensor = img_tensor.to(device)
                try:
                    results = model.calibrate(img_tensor, camera_model="pinhole")
                    grav = results["gravity"]
                    grav_cam = grav.vec3d.squeeze(0).cpu().numpy()
                    up_conf = results["up_confidence"].mean().item()
                    lat_conf = results["latitude_confidence"].mean().item()
                    conf = (up_conf + lat_conf) / 2.0
                    R_w2c = extrinsics[idx, :3, :3]
                    grav_world = R_w2c.T @ grav_cam
                    gravity_world_vecs.append(grav_world)
                    confidences.append(conf)
                    per_frame_info.append({
                        'frame_id': int(idx),
                        'grav_cam': grav_cam.tolist(),
                        'grav_world': grav_world.tolist(),
                        'confidence': conf,
                        'source': 'fresh_geocalib_inference',
                    })
                except Exception as e:
                    per_frame_info.append({
                        'frame_id': int(idx),
                        'error': str(e),
                        'source': 'fresh_geocalib_inference',
                    })

    if len(gravity_world_vecs) == 0:
        return np.eye(3), np.zeros(3), {
            'reason': 'geocalib_no_frames',
            'n_attempted': n_attempted,
            'per_frame': per_frame_info,
        }

    vecs = torch.from_numpy(np.stack(gravity_world_vecs)).float()  # [N, 3] world coords
    confs = torch.tensor(confidences)  # [N]

    def spherical_mean(v, w=None):
        if w is not None:
            w = w / w.sum()
            m = (v * w.unsqueeze(-1)).sum(dim=0)
        else:
            m = v.mean(dim=0)
        return torch.nn.functional.normalize(m, dim=-1)

    mean_vec = spherical_mean(vecs)
    dots = (vecs * mean_vec.unsqueeze(0).expand_as(vecs)).sum(dim=-1).clamp(-1.0, 1.0)
    angles = torch.acos(dots)
    median_angle = angles.median()
    mad = (angles - median_angle).abs().median().clamp(min=1e-6)
    threshold = median_angle + mad_threshold * mad
    inlier_mask = angles <= threshold
    n_inliers = inlier_mask.sum().item()

    if n_inliers == 0:
        return np.eye(3), np.zeros(3), {
            'reason': 'geocalib_all_outliers',
            'n_frames': len(vecs),
            'per_frame': per_frame_info,
        }

    inlier_vecs = vecs[inlier_mask]
    inlier_confs = confs[inlier_mask]
    final_vec = spherical_mean(inlier_vecs, w=inlier_confs)

    # final_vec 是世界坐标系下的 estimated UP, floor_normal = gravity (UP)
    gravity_world = final_vec.numpy()  # [3], world coords, points UP
    floor_normal = gravity_world / np.linalg.norm(gravity_world)  # API vector already points UP

    all_points = world_points.reshape(-1, 3)
    floor_centroid = _estimate_floor_centroid(all_points, floor_normal, bottom_percentile=10)

    # VGGT extrinsics 是 w2c (world→camera): p_cam = R @ p_world + t
    # 相机在世界坐标的位置 = -R.T @ t (不是 t 本身)
    R_w2c_all = extrinsics[:, :3, :3]  # (N, 3, 3)
    t_w2c = extrinsics[:, :3, 3]       # (N, 3)
    camera_positions = -np.einsum('nji,nj->ni', R_w2c_all, t_w2c)  # (N, 3) cam_pos = -R.T @ t
    floor_normal = _orient_floor_normal(
        floor_normal, floor_centroid, all_points, camera_positions=camera_positions
    )

    R, t = _build_R_t_from_floor(world_points, floor_normal, floor_centroid, wall_normal_1=None)

    # ── 质量判据 ──
    # 旧判据: abs(R[2,2]) < quality_threshold, 依据是"R[2,2] = floor_normal[2],
    # 理想值 ≈ ±1.0"。这个前提要求 VGGT 的 world 坐标系是 z-up。
    #
    # 该前提已被证伪。全库 46 个场景的实测:
    #   |R[2,2]| 中位数 0.42, 仅 3 个 > 0.9, 最极端 egodex_28 只有 0.047
    #   (floor_normal 与 z 轴夹角 87.3°)。
    # 但 egodex_28 对齐后 floor 类物体贴合偏差中位数仅 5.3cm。
    # 即 R[2,2] 衡量的是"VGGT 恰好把哪个轴当上"这个逐场景变化的坐标惯例,
    # 与对齐正确性无关。若阈值回退到原来的 0.5, 会有 29/46 = 63% 的正确对齐
    # 被误判失败并触发无谓降级。
    #
    # 新判据的依据: floor_normal 取自重力的反方向, 方向天然正确 —— 不需要
    # "方向检查"。真正需要检查的是"重力估计本身可不可信"。重力是同一个物理量,
    # 与相机姿态无关, 因此各帧相机系重力经 R_w2c.T 转到世界系后应当高度一致。
    # 用这个离散度 (median_angle) 和内点率衡量, 二者都不依赖 VGGT 的坐标惯例。
    _ok, quality, _reason = _gravity_consistency_quality(
        vecs.numpy(), inlier_mask=inlier_mask.numpy(), confidences=confs.numpy(),
        max_angle_deg=max_gravity_angle_deg, min_inlier_ratio=min_inlier_ratio,
    )
    # 仅作记录追溯, 不参与判定 (见上)
    quality['R22_abs_not_a_metric'] = abs(float(R[2, 2]))

    if not _ok:
        return np.eye(3), np.zeros(3), {
            'reason': _reason,
            'method': 'geocalib',
            'quality': quality,
            'gravity_world': gravity_world.tolist(),
            'floor_normal': floor_normal.tolist(),
            'floor_centroid': floor_centroid.tolist(),
            'n_frames': len(vecs),
            'n_inliers': n_inliers,
            'per_frame': per_frame_info,
            'extrinsics_convention': 'w2c (world→camera)',
            'geocalib_vec3d_convention': 'camera_up; legacy gravity_world stores up',
            'gravity_transform': 'grav_world = R_w2c.T @ grav_cam (= R_c2w @ grav_cam, camera→world)',
            'camera_position_transform': 'cam_pos = -R_w2c.T @ t_w2c (w2c 的 t 不是相机位置)',
        }

    return R, t, {
        'method': 'geocalib',
        'quality': quality,
        'gravity_world': gravity_world.tolist(),
        'floor_normal': floor_normal.tolist(),
        'floor_centroid': floor_centroid.tolist(),
        'n_frames': len(vecs),
        'n_inliers': n_inliers,
        'per_frame': per_frame_info,
        'extrinsics_convention': 'w2c (world→camera)',
        'geocalib_vec3d_convention': 'camera_up; legacy gravity_world stores up',
            'gravity_transform': 'grav_world = R_w2c.T @ grav_cam (= R_c2w @ grav_cam, camera→world)',
        'camera_position_transform': 'cam_pos = -R_w2c.T @ t_w2c (w2c 的 t 不是相机位置)',
    }


def align_vggt_predictions(predictions, R, t):
    '''
    Align the VGGt predictions to the room coordinate system using the given rotation and translation.
    
    Args:
    - predictions: dictionary containing VGGt predictions.
    - R: numpy array of shape (3, 3) representing the rotation matrix to align the scene to the room coordinate system.
    - t: numpy array of shape (3,) representing the translation vector to align the scene to the room coordinate system.
    Returns:
    - predictions: dictionary containing the aligned VGGt predictions.
    '''

    # Update extrinsic matrices in predictions
    c2w_old = predictions["extrinsics"]  # shape: (N, 4, 4)
    R_c2w_old = c2w_old[:, :3, :3]      # shape: (N, 3, 3)
    t_c2w_old = c2w_old[:, :3, 3]       # shape: (N, 3)
    R_c2w_new = R_c2w_old @ R.T           # shape: (N, 3, 3)
    t_c2w_new = t_c2w_old - (R_c2w_new @ t)  # shape: (N, 3)
    predictions["extrinsics"][:, :3, :3] = R_c2w_new
    predictions["extrinsics"][:, :3, 3] = t_c2w_new

    # update world points in predictions
    predictions['world_points'] = predictions['world_points'] @ R.T + t

    # update pcd
    if predictions.get('point_cloud_data') is not None:
        predictions['point_cloud_data'].apply_transform(np.vstack([np.hstack([R, t.reshape(3, 1)]), [0, 0, 0, 1]]))
    return predictions

def get_optimal_view_frame_id(world_points, instance_masks, motion_threshold=0.10, world_points_conf=None):
    '''
    Get the optimal view frame id for each instance.
    Uses robust motion detection: computes per-frame centroid displacement,
    then uses median displacement to distinguish true motion from VGGT drift.

    Args:
        world_points: numpy array of shape (T, H, W, 3)
        instance_masks: list of dicts with 'frame_id' and 'mask'
        motion_threshold: median displacement threshold (meters) for dynamic classification
        world_points_conf: optional numpy array of shape (T, H, W), confidence weights (≥1.05)
    Returns:
        (optimal_frame_id, is_dynamic, motion_info)
        - optimal_frame_id: int
        - is_dynamic: bool
        - motion_info: dict with median_disp, max_disp, first_valid_frame, num_valid_frames
    '''
    centroids = []
    for instance_mask in instance_masks:
        frame_id = instance_mask['frame_id']
        mask = instance_mask['mask']
        pointmap = world_points[frame_id]
        valid = mask > 0
        if not np.any(valid):
            centroids.append((frame_id, None))
            continue
        pts = pointmap[valid]
        finite = np.all(np.isfinite(pts), axis=-1)
        if not np.any(finite):
            centroids.append((frame_id, None))
            continue
        # 置信度加权质心
        if world_points_conf is not None:
            confs = world_points_conf[frame_id][valid]
            # 自适应置信度阈值: 取 conf 的 10th percentile
            conf_thresh = np.percentile(confs[finite], 10)
            conf_mask = finite & (confs > conf_thresh)
            if not np.any(conf_mask):
                conf_mask = finite
            weights = confs[conf_mask]
            w_pts = pts[conf_mask]
            centroid = np.average(w_pts, axis=0, weights=weights)
        else:
            centroid = np.mean(pts[finite], axis=0)
        centroids.append((frame_id, centroid))

    valid_centroids = [(fid, c) for fid, c in centroids if c is not None]
    num_valid_frames = len(valid_centroids)

    if num_valid_frames < 2:
        first_valid_frame = valid_centroids[0][0] if valid_centroids else instance_masks[0]['frame_id']
        motion_info = {'median_disp': 0.0, 'max_disp': 0.0,
                       'first_valid_frame': first_valid_frame, 'num_valid_frames': num_valid_frames}
        return first_valid_frame, False, motion_info

    # 时间平滑: 中值滤波 (窗口=5)
    from scipy.signal import medfilt
    centroid_arr = np.array([c for _, c in valid_centroids])
    if len(centroid_arr) >= 5:
        smoothed = np.zeros_like(centroid_arr)
        for axis in range(3):
            smoothed[:, axis] = medfilt(centroid_arr[:, axis], kernel_size=5)
        valid_centroids = [(valid_centroids[i][0], smoothed[i]) for i in range(len(valid_centroids))]

    consecutive_disps = []
    for i in range(1, len(valid_centroids)):
        disp = np.linalg.norm(valid_centroids[i][1] - valid_centroids[i-1][1])
        consecutive_disps.append(disp)

    disps = np.array(consecutive_disps)

    # MAD 离群点剔除
    med = np.median(disps)
    mad = np.median(np.abs(disps - med))
    if mad > 1e-6:
        z_scores = 0.6745 * (disps - med) / mad
        inlier_mask = np.abs(z_scores) < 3.5
        clean_disps = disps[inlier_mask]
    else:
        clean_disps = disps

    median_disp = float(np.median(clean_disps)) if len(clean_disps) > 0 else 0.0
    max_disp = float(np.max(clean_disps)) if len(clean_disps) > 0 else 0.0
    first_valid_frame = valid_centroids[0][0]

    is_dynamic = median_disp > motion_threshold

    motion_info = {
        'median_disp': round(median_disp, 4),
        'max_disp': round(max_disp, 4),
        'first_valid_frame': first_valid_frame,
        'num_valid_frames': num_valid_frames,
    }

    # 资产帧选择与动态判定分离:
    # - 无置信度: 保留历史 3D surface-area 最大帧行为。
    # - 有置信度: 先按序列相对置信度和绝对可靠点比例过滤，再按 2D mask 可见面积选帧。
    confidence_floor = 1.05  # world_points_conf 的有效置信度下限
    min_reliable_point_ratio = 0.50
    frame_selection = {
        'policy': 'legacy_3d_surface_area',
        'confidence_available': world_points_conf is not None,
        'confidence_floor': confidence_floor if world_points_conf is not None else None,
        'relative_confidence_threshold': None,
        'min_reliable_point_ratio': min_reliable_point_ratio if world_points_conf is not None else None,
        'fallback': False,
        'fallback_reason': None,
        'selected_frame_id': None,
        'selected_reason': None,
        'frames': [],
    }

    if world_points_conf is None:
        optimal_frame_id = -1
        max_area = 0
        for instance_mask in instance_masks:
            frame_id = instance_mask['frame_id']
            mask = instance_mask['mask']
            pointmap = world_points[frame_id]
            area = compute_surface_area_from_pointmap(pointmap, mask)
            frame_selection['frames'].append({
                'frame_id': int(frame_id),
                'mask_area_px': int(np.count_nonzero(mask)),
                'median_confidence': None,
                'reliable_point_ratio': None,
                'surface_area_3d': float(area),
                'reliable': None,
                'selection_reason': 'legacy_3d_surface_area',
            })
            if area > max_area:
                max_area = area
                optimal_frame_id = frame_id
        if optimal_frame_id < 0:
            optimal_frame_id = first_valid_frame
            frame_selection['fallback'] = True
            frame_selection['fallback_reason'] = 'no_positive_3d_surface_area'
        frame_selection['selected_frame_id'] = int(optimal_frame_id)
        frame_selection['selected_reason'] = 'legacy_max_3d_surface_area'
        for record in frame_selection['frames']:
            if record['frame_id'] == int(optimal_frame_id):
                record['selection_reason'] = 'selected_legacy_max_3d_surface_area'
                break
    else:
        confidence_records = []
        frame_records = []
        for instance_mask in instance_masks:
            frame_id = int(instance_mask['frame_id'])
            mask = np.asarray(instance_mask['mask']) > 0
            mask_area_px = int(np.count_nonzero(mask))
            pointmap = world_points[frame_id]
            points = pointmap[mask]
            point_finite = np.all(np.isfinite(points), axis=-1) if len(points) else np.zeros(0, dtype=bool)
            conf_values = np.asarray(world_points_conf[frame_id])[mask]
            conf_finite = np.isfinite(conf_values)
            valid_conf = point_finite & conf_finite
            median_confidence = (float(np.median(conf_values[valid_conf]))
                                 if np.any(valid_conf) else None)
            if median_confidence is not None:
                confidence_records.append(median_confidence)
            record = {
                'frame_id': frame_id,
                'mask_area_px': mask_area_px,
                'median_confidence': median_confidence,
                'reliable_point_ratio': 0.0,
                'surface_area_3d': float(compute_surface_area_from_pointmap(pointmap, mask)),
                'reliable': False,
                'selection_reason': 'not_evaluated',
                '_point_finite': point_finite,
                '_conf_finite': conf_finite,
                '_conf_values': conf_values,
            }
            frame_records.append(record)

        if confidence_records:
            sequence_median = float(np.median(confidence_records))
            confidence_mad = float(np.median(np.abs(np.asarray(confidence_records) - sequence_median)))
            robust_margin = max(3.0 * 1.4826 * confidence_mad,
                                0.10 * max(abs(sequence_median), confidence_floor))
            relative_confidence_threshold = max(confidence_floor, sequence_median - robust_margin)
        else:
            sequence_median = None
            confidence_mad = None
            relative_confidence_threshold = confidence_floor

        frame_selection.update({
            'policy': 'confidence_filter_then_2d_mask_area',
            'sequence_median_confidence': sequence_median,
            'sequence_mad_confidence': confidence_mad,
            'relative_confidence_threshold': float(relative_confidence_threshold),
        })

        reliable_records = []
        for record in frame_records:
            median_confidence = record['median_confidence']
            mask_area_px = record['mask_area_px']
            point_finite = record.pop('_point_finite')
            conf_finite = record.pop('_conf_finite')
            conf_values = record.pop('_conf_values')
            if mask_area_px <= 0 or median_confidence is None:
                record['selection_reason'] = 'no_mask_or_finite_confidence_points'
                continue
            reliable_points = (point_finite & conf_finite
                               & (conf_values >= relative_confidence_threshold))
            reliable_ratio = float(np.count_nonzero(reliable_points) / mask_area_px)
            record['reliable_point_ratio'] = reliable_ratio
            if median_confidence < confidence_floor:
                record['selection_reason'] = 'rejected_below_absolute_confidence_floor'
                continue
            if median_confidence < relative_confidence_threshold:
                record['selection_reason'] = 'rejected_below_sequence_relative_confidence'
                continue
            if reliable_ratio < min_reliable_point_ratio:
                record['selection_reason'] = 'rejected_low_reliable_point_ratio'
                continue
            record['reliable'] = True
            record['selection_reason'] = 'reliable_not_selected'
            reliable_records.append(record)

        if reliable_records:
            # Python max is stable for ties: retain the earliest listed frame on equal 2D area.
            selected = max(reliable_records, key=lambda rec: rec['mask_area_px'])
            optimal_frame_id = selected['frame_id']
            selected['selection_reason'] = 'selected_largest_2d_mask_among_reliable'
            frame_selection['selected_reason'] = 'largest_2d_mask_area_among_confidence_reliable_frames'
            frame_selection['fallback'] = False
        else:
            # Confidence is present but cannot identify a reliable frame. Keep the old
            # geometric choice as an explicit fallback and expose that it was not confidence-vetted.
            optimal_frame_id = -1
            max_area = 0
            for record in frame_records:
                area = record['surface_area_3d']
                if area > max_area:
                    max_area = area
                    optimal_frame_id = record['frame_id']
            if optimal_frame_id < 0:
                optimal_frame_id = first_valid_frame
                frame_selection['fallback_reason'] = (
                    'no_reliable_confidence_frames_and_no_positive_3d_surface_area')
            else:
                frame_selection['fallback_reason'] = 'no_reliable_confidence_frames'
            frame_selection['policy'] = 'confidence_unavailable_fallback_legacy_3d_surface_area'
            frame_selection['fallback'] = True
            frame_selection['selected_reason'] = 'fallback_legacy_3d_surface_area_unconfidence_vetted'
            for record in frame_records:
                if record['frame_id'] == int(optimal_frame_id):
                    record['selection_reason'] = 'selected_fallback_legacy_3d_surface_area'
                    break

        frame_selection['selected_frame_id'] = int(optimal_frame_id)
        frame_selection['frames'] = frame_records

    motion_info['frame_selection'] = frame_selection
    return optimal_frame_id, is_dynamic, motion_info

def get_walls_info(world_points, wall_masks):
    '''
    Get the wall info from the world points and wall masks in the aligned room coordinate system. 
    Args:
        world_points: numpy array of shape (T, H, W, 3) representing the 3D coordinates of each pixel in each frame.
        wall_masks: list of dictionaries containing 'frame_id' and 'mask' for detected walls.
    Returns:   A list of dictionaries containing wall info, each dictionary contains:
        {
            'axis': 'x' or 'y', the axis of the wall,
            'position': float, the position of the wall along the axis,
            'span': tuple of two floats, the start and end position of the wall along the other axis
        }
    '''
    wall_candidates = []
    for wall_mask in wall_masks:
        frame_id = wall_mask['frame_id']
        mask = wall_mask['mask']
        pointmap = world_points[frame_id]  # shape (H, W, 3)
        plane_info = get_plane_info(pointmap, mask)
        normal = plane_info['normal']
        mean_distance = plane_info['mean_distance']
        # filter out the wall planes with large mean distance (indicating poor plane fitting and likely wrong segmentation)
        if mean_distance > 0.1:
            continue
        # We only consider the walls that are roughly vertical (normal vector close to x or y axis)
        if np.abs(np.dot(normal, np.array([1, 0, 0]))) > np.cos(np.radians(10)):
            axis = 'x'
            position = np.mean(pointmap[mask][:, 0])
            other_axis_coords = pointmap[mask][:, 1]
            span = (np.min(other_axis_coords), np.max(other_axis_coords))
        elif np.abs(np.dot(normal, np.array([0, 1, 0]))) > np.cos(np.radians(10)):
            axis = 'y'
            position = np.mean(pointmap[mask][:, 1])
            other_axis_coords = pointmap[mask][:, 0]
            span = (np.min(other_axis_coords), np.max(other_axis_coords))
        else:
            continue
        wall_candidates.append({
            'axis': axis,
            'position': float(position),
            'span': (float(span[0]), float(span[1])),
        })

    # Cluster the detected walls based on their axis and position to get the final wall info
    if len(wall_candidates) == 0:
        return []

    all_points = world_points.reshape(-1, 3)
    x_threshold = (np.max(all_points[:, 0]) - np.min(all_points[:, 0])) / 10.0
    y_threshold = (np.max(all_points[:, 1]) - np.min(all_points[:, 1])) / 10.0

    clustered_walls = []
    for axis in ('x', 'y'):
        axis_candidates = [w for w in wall_candidates if w['axis'] == axis]
        if len(axis_candidates) == 0:
            continue

        axis_candidates.sort(key=lambda w: w['position'])
        threshold = x_threshold if axis == 'x' else y_threshold

        clusters = []
        current_cluster = [axis_candidates[0]]
        for candidate in axis_candidates[1:]:
            if abs(candidate['position'] - current_cluster[-1]['position']) < threshold:
                current_cluster.append(candidate)
            else:
                clusters.append(current_cluster)
                current_cluster = [candidate]
        clusters.append(current_cluster)

        for cluster in clusters:
            position = float(np.mean([w['position'] for w in cluster]))
            span_start = float(np.min([w['span'][0] for w in cluster]))
            span_end = float(np.max([w['span'][1] for w in cluster]))
            clustered_walls.append({
                'axis': axis,
                'position': position,
                'span': (span_start, span_end),
            })

    return clustered_walls