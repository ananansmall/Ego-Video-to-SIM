import json
import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

ROOT = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle')
BASE = ROOT / 'ras-r1.rdYfGP'
OUT = Path(__file__).resolve().parent
raw = np.load(BASE / 'ras_map/ras_raw.npz')
manifest = json.loads((BASE / 'ras/source_manifest.json').read_text())
assert np.array_equal(raw['source_frames'], manifest['extrinsic_source_frames'])
mask_data = pickle.load(open(BASE / 'ras/_pre_dedup_masks.pkl', 'rb'))['all_masks']
cal = json.loads((BASE / 'ras/coordinate_alignment.json').read_text())
A, t = np.asarray(cal['R']), np.asarray(cal['t'])

def instance_mask(label, sample):
    return next(item['mask'] for instance in mask_data[label] for item in instance if item['frame_id'] == sample)

def fit_plane(points):
    rng = np.random.default_rng(40)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(250):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        inliers = np.abs((points - a) @ normal) <= 0.015
        if inliers.sum() > best.sum():
            best = inliers
    center = points[best].mean(axis=0)
    _, _, axes = np.linalg.svd(points[best] - center, full_matrices=False)
    normal = axes[-1]
    return center, normal, best

def room(points):
    return (A @ points.T).T + t

results = []
for frame, support in [(12, 'table'), (517, 'white plastic chair'), (560, 'white plastic chair'), (580, 'white plastic chair'), (588, 'white plastic chair'), (591, 'white plastic chair')]:
    sample = int(np.where(raw['source_frames'] == frame)[0][0])
    bottle_mask = instance_mask('plastic bottle', sample)
    support_mask = instance_mask(support, sample)
    points = raw['points'][sample]
    ring = binary_dilation(bottle_mask, iterations=18) & support_mask
    patch = points[ring]
    bottle = points[bottle_mask]
    center, normal, inliers = fit_plane(patch)
    gap = (bottle - center) @ normal
    contact = bottle[np.abs(gap) <= 0.008]
    w2c = raw['w2c'][sample]
    cam_points = (w2c[:3, :3] @ points.reshape(-1, 3).T).T + w2c[:3, 3]
    depth_error = float(np.nanmax(np.abs(cam_points[:, 2].reshape(points.shape[:2]) - raw['depth'][sample])))
    room_normal = A @ normal
    results.append({
        'frame': frame,
        'source_frame_sample': sample,
        'support': support,
        'bottle_mask_pixels': int(bottle_mask.sum()),
        'support_mask_pixels': int(support_mask.sum()),
        'support_ring_pixels': int(ring.sum()),
        'plane_inliers': int(inliers.sum()),
        'plane_ring_points': int(len(patch)),
        'plane_fit_median_residual_mm': float(np.median(np.abs((patch[inliers] - center) @ normal)) * 1000),
        'plane_center_ras_world_m': center.tolist(),
        'plane_normal_ras_world': normal.tolist(),
        'plane_center_room_m': room(center[None])[0].tolist(),
        'plane_normal_room': room_normal.tolist(),
        'bottle_points_within_8mm_of_plane': int(len(contact)),
        'bottle_nearest_plane_distance_mm': float(np.min(np.abs(gap)) * 1000),
        'bottle_points_near_plane_center_room_m': np.median(room(contact), axis=0).tolist(),
        'w2c_depth_consistency_max_error_m': depth_error,
    })

payload = {
    'source_frames': raw['source_frames'].tolist(),
    'observation_note': 'RAS point maps and SAM masks are model-derived RGB-D reconstruction, not sensor-calibrated depth. Room coordinates follow stage1_strict and are not independently verified metric gravity/scale.',
    'method': 'For each exact sampled source frame, intersect the per-instance support mask with an 18-pixel dilation of the bottle mask; fit a deterministic 250-draw RANSAC plane with 15 mm inlier tolerance; summarize bottle points within 8 mm of that plane. W2C transforms are checked against the saved per-pixel predicted depth.',
    'patches': results,
}
(OUT / 'contact_patches.json').write_text(json.dumps(payload, indent=2))
print(json.dumps(payload, indent=2))
