#!/usr/bin/env python3
"""Check source-RGB-D surface candidates under fixed-scale flask mask fits."""
import json
from pathlib import Path
import cv2
import numpy as np
import trimesh

EP = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5')
REG = EP / 'registration-keyframes.ruwkkg2l'
OUT = EP / 'replay-oven-agile.support-high'
ASSET = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/actual-flask-sam3d-20261112/flask_F509_sam3d_local.glb')
SCALE_M_PER_UNIT = 0.14426009472906062
ROI = {'x': [-5.46, -5.17], 'y': [1.49, 1.64]}

raw = np.load(REG / 'ras_raw.npz')
map_data = json.loads((REG / 'camera_mount_local_floor_1.json').read_text())
poses = json.loads((OUT / 'visible_flask_447_455.json').read_text())
R = np.asarray(map_data['rotation'])
scale = float(map_data['scale'])
translation = np.asarray(map_data['translation'])
mesh = next(iter(trimesh.load(ASSET, force='scene').geometry.values()))
vertices = mesh.vertices * SCALE_M_PER_UNIT


def point_frame(frame):
    matches = np.flatnonzero(raw['source_frames'] == frame)
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one RAS row for source frame {frame}; got {len(matches)}')
    i = int(matches[0])
    # Match the metric gauge used by the sparse RGB mask fit; no scene XY shift.
    points = scale * (raw['points'][i] @ R.T) + translation
    return points.reshape(-1, 3), raw['confidence'][i].reshape(-1)


def fit_height_band(frame, z_range):
    p, conf = point_frame(frame)
    keep = (
        (p[:, 0] >= ROI['x'][0]) & (p[:, 0] <= ROI['x'][1]) &
        (p[:, 1] >= ROI['y'][0]) & (p[:, 1] <= ROI['y'][1]) &
        (p[:, 2] >= z_range[0]) & (p[:, 2] <= z_range[1]) & (conf > 2)
    )
    q = p[keep]
    if len(q) < 20:
        raise ValueError(f'Too few points in F{frame} band {z_range}: {len(q)}')
    center = q.mean(axis=0)
    _, _, V = np.linalg.svd(q - center, full_matrices=False)
    normal = V[-1]
    if normal[2] < 0:
        normal = -normal
    residual = (q - center) @ normal
    return {
        'point_count': int(len(q)), 'center_m': center.tolist(), 'normal': normal.tolist(),
        'tilt_deg': float(np.degrees(np.arccos(np.clip(normal[2], -1, 1)))),
        'p95_abs_plane_residual_mm': float(np.quantile(np.abs(residual), .95) * 1000),
        'xyz_extent_m': np.ptp(q, axis=0).tolist(),
    }


planes = {}
for frame in [394, 405, 418, 430, 440, 447, 450, 455, 462, 469, 475, 482]:
    planes[str(frame)] = {'z_1p22_band': fit_height_band(frame, (1.205, 1.235))}
planes['447']['z_1p385_upper_layer'] = fit_height_band(447, (1.36, 1.40))
for row in poses['poses']:
    frame = row['frame']
    surf = planes[str(frame)]['z_1p22_band']
    center, normal = np.asarray(surf['center_m']), np.asarray(surf['normal'])
    clearances = []
    for index, candidate in enumerate(row['candidates']):
        if candidate['visible_strip_iou'] < .85:
            continue
        T = np.asarray(candidate['T_world_from_scaled_mesh'])
        world = vertices @ T[:3, :3].T + T[:3, 3]
        dist = (world - center) @ normal
        clearances.append({
            'candidate': index, 'visible_strip_iou': candidate['visible_strip_iou'],
            'mesh_bottom_z_m': candidate['bottom_z_m'],
            'min_plane_distance_mm': float(dist.min() * 1000),
            'p05_plane_distance_mm': float(np.quantile(dist, .05) * 1000),
            'median_plane_distance_mm': float(np.median(dist) * 1000),
        })
    planes[str(frame)]['visible_flask_clearance_to_z1p22_band'] = clearances

upper = planes['447']['z_1p385_upper_layer']
upper_center, upper_normal = np.asarray(upper['center_m']), np.asarray(upper['normal'])
upper_distances = []
for index, candidate in enumerate(next(x for x in poses['poses'] if x['frame'] == 447)['candidates']):
    if candidate['visible_strip_iou'] < .85:
        continue
    T = np.asarray(candidate['T_world_from_scaled_mesh'])
    world = vertices @ T[:3, :3].T + T[:3, 3]
    dist = (world - upper_center) @ upper_normal
    upper_distances.append({
        'candidate': index, 'visible_strip_iou': candidate['visible_strip_iou'],
        'min_plane_distance_mm': float(dist.min() * 1000),
        'max_plane_distance_mm': float(dist.max() * 1000),
    })

rack = json.loads((REG / 'support_plane_candidates.json').read_text())['oven_rack_candidates']['447']
rack_center, rack_normal = np.asarray(rack['center_m']), np.asarray(rack['normal'])
rack_clearances = []
for row in poses['poses']:
    for index, candidate in enumerate(row['candidates']):
        if candidate['visible_strip_iou'] < .85:
            continue
        T = np.asarray(candidate['T_world_from_scaled_mesh'])
        world = vertices @ T[:3, :3].T + T[:3, 3]
        dist = (world - rack_center) @ rack_normal
        rack_clearances.append({'frame': row['frame'], 'candidate': index, 'visible_strip_iou': candidate['visible_strip_iou'], 'min_plane_distance_mm': float(dist.min() * 1000), 'p05_plane_distance_mm': float(np.quantile(dist, .05) * 1000)})
report = {
    'scope': 'Height-band PCA is a candidate surface screen, not proof the band is a shelf or support. F475/F482 are later empty-region controls. Distances are in the same sparse-RAS metric gauge as the visible flask mask fits.',
    'inputs': {
        'rgbd': str(REG / 'ras_raw.npz'), 'intrinsics': raw['K_mean'].tolist(),
        'camera_mount': str(REG / 'camera_mount_local_floor_1.json'),
        'fixed_scale_m_per_model_unit': SCALE_M_PER_UNIT,
        'fixed_scale_mask_fit': str(OUT / 'visible_flask_447_455.json'),
        'flask_mesh': str(ASSET), 'region_xy_m': ROI,
        'source_frame_map': raw['source_frames'].tolist(),
    },
    'intermediate_surface_candidates': planes,
    'upper_layer_F447': {'surface_candidate': upper, 'visible_flask_distances': upper_distances},
    'lower_rack_F447': {
        'plane_center_m': rack['center_m'], 'normal': rack['normal'],
        'tilt_deg': rack['tilt_deg'], 'plane_p95_mm': rack['plane_p95_mm'],
        'source_pixel_roi': rack['pixel_roi'],
        'visible_flask_clearances': rack_clearances,
    },
    'interpretation': {
        'first_source_pose_with_this_direct_flask_mask': 447,
        'uncertainty': 'F447/F450/F455 fitted poses are partial visible-surface SAM3 fits; the flask bottom is unobserved. Multiple high-IoU hypotheses keep their bottom ≥55 mm above the plane-like z≈1.22 m layer and ≥154 mm above the measured lower rack. The upper z≈1.385 m layer is overhead; it is not a supporting surface.',
        'support_identity': 'The z≈1.22 m point layer persists before/during/after extraction and has 11–16 mm P95 PCA residual across a broad ROI. Its physical identity is unresolved (shelf, cavity/wall, or other static structure); it cannot support the fitted F447–455 flask poses because of the measured vertical gap.',
        'gate': 'No verified pre-lift support pose is available in F447–467. Those first direct flask masks show an already elevated, hand-contacted object; earlier F394–440 source identity/support remains ambiguous. Do not launch AGILE or a full replay from these late poses.',
    },
}
path = OUT / 'intermediate_surface_clearance.json'
path.write_text(json.dumps(report, indent=2) + '\n')
print(path)
