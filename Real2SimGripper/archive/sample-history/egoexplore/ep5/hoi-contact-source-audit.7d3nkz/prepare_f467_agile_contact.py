#!/usr/bin/env python3
"""Assemble one exact-source-frame AGILE HOI input without touching source assets."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
EP = ROOT / 'examples/egoexplore/ep5'
OUT = Path(__file__).resolve().parent / 'agile_f467_contact'
VIDEO = Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4')
EF = Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven')
FIT = EP / 'agile-F467-source-fit.npsxwiys'
MANO = FIT / 'seq_mano_right'
RAS_DIR = EP / 'registration-keyframes.ruwkkg2l/full_ras_audit'
RAS = np.load(RAS_DIR / 'ras_raw.npz')
REG = json.loads((RAS_DIR / 'camera_mount_local_floor_1.json').read_text())
POSES = json.loads((RAS_DIR / 'visible_flask_pose_track_fits_fast.json').read_text())['fits']
MASK_ASSET = ROOT / 'examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/actual-flask-sam3d-20261112'
MASK_FILE = MASK_ASSET / 'early_flask_masks.npz'
MESH = EP / 'replay-oven-agile.stageb-high/release_anchor/seq/object_pose/scaled_mesh.obj'
FRAME = 467

frame_map = json.loads((MANO / 'source_frame_map.json').read_text())
source_manifest = json.loads((FIT / 'frame_manifest.json').read_text())
assert frame_map['frames'][0]['source_video_frame_id'] == FRAME
assert frame_map['frames'][0]['ef3r_timestamp_sec'] == float(np.load(EF / 'camera/timestamps_sec.npy')[FRAME])
assert abs(float(frame_map['frames'][0]['source_video_time_sec']) - float(np.load(EF / 'camera/timestamps_sec.npy')[FRAME])) < .001
assert FRAME in RAS['source_frames']
ri = int(np.flatnonzero(RAS['source_frames'] == FRAME)[0])
assert int(RAS['source_frames'][ri]) == FRAME
mask_data = np.load(MASK_FILE)
mask = np.asarray(mask_data['f467'][6], dtype=bool)
assert mask.shape == RAS['depth'][ri].shape == (368, 720)
fit = POSES[str(FRAME)]
T_world_obj = np.asarray(fit['T_metric_from_scaled_local'], dtype=np.float64)
assert abs(float(fit['silhouette_hull_iou']) - .904946251) < 1e-3
R_floor = np.asarray(REG['rotation'], dtype=np.float64)
t_floor = np.asarray(REG['translation'], dtype=np.float64)
scale_floor = float(REG['scale'])
w2c = np.asarray(RAS['w2c'][ri], dtype=np.float64)
R_cam_to_world = R_floor @ w2c[:3, :3].T
cam_world = scale_floor * R_floor @ (-w2c[:3, :3].T @ w2c[:3, 3]) + t_floor
T_world_cam = np.eye(4)
T_world_cam[:3, :3] = R_cam_to_world
T_world_cam[:3, 3] = cam_world
T_cam_obj = np.linalg.inv(T_world_cam) @ T_world_obj
assert np.allclose(T_cam_obj[:3, :3].T @ T_cam_obj[:3, :3], np.eye(3), atol=2e-5)
assert np.linalg.det(T_cam_obj[:3, :3]) > .999

seq = OUT / 'seq'
for rel in ('rgb', 'moge/depth', 'mask/hand', 'mask/object', 'wilor', 'hand_processed', 'object_pose/ob_in_cam'):
    (seq / rel).mkdir(parents=True, exist_ok=True)
# Exact source image and MANO fit from parent output; no rerun or cross-hand substitution.
for src, dst in (
    (MANO / 'rgb/00000.png', seq / 'rgb/00000.png'),
    (MANO / 'moge/cam_K.txt', seq / 'moge/cam_K.txt'),
    (MANO / 'mask/hand/00000.png', seq / 'mask/hand/00000.png'),
):
    dst.write_bytes(src.read_bytes())
for sub in ('wilor', 'hand_processed'):
    for src in (MANO / sub).glob('*.npz'):
        (seq / sub / src.name).write_bytes(src.read_bytes())
# Reuse the existing same-frame SAM3 candidate 6 mask and fitted pose; do not segment again.
mask_full = cv2.resize(mask.astype(np.uint8), (1920, 970), interpolation=cv2.INTER_NEAREST)
assert cv2.imwrite(str(seq / 'mask/object/00000.png'), mask_full * 255)
# Supply exact same-frame registered RAS depth as an input only; depth loss remains off.
depth_m = np.asarray(RAS['depth'][ri], dtype=np.float32) * scale_floor
depth_m = cv2.resize(depth_m, (1920, 970), interpolation=cv2.INTER_NEAREST)
depth_mm = np.clip(np.rint(depth_m * 1000), 0, 65535).astype(np.uint16)
assert cv2.imwrite(str(seq / 'moge/depth/00000.png'), depth_mm)
for src in (MESH, MESH.parent / 'material.mtl', MESH.parent / 'material_0.png'):
    assert src.exists(), src
    (seq / 'object_pose' / src.name).write_bytes(src.read_bytes())
np.savetxt(seq / 'object_pose/ob_in_cam/000000.txt', T_cam_obj, fmt='%.10f')
source_time = float(frame_map['frames'][0]['source_video_time_sec'])
meta = {
    'source_frame': FRAME,
    'source_time_sec': source_time,
    'source_video': str(VIDEO),
    'source_video_sha256': source_manifest['source_video_sha256'],
    'source_rgb': str(MANO / 'rgb/00000.png'),
    'source_rgb_hash_sha256': hashlib.sha256((seq / 'rgb/00000.png').read_bytes()).hexdigest(),
    'hand_input': str(MANO),
    'hand_side': 'right',
    'hand_fit_marker_residual_mm': 6.5722232684493065,
    'same_frame_object_mask_source': str(MASK_FILE),
    'same_frame_object_mask_candidate': 6,
    'mask_shape_source_hw': list(mask.shape),
    'mask_area_source_px': int(mask.sum()),
    'mask_area_agile_1920x970_px': int((mask_full > 0).sum()),
    'same_frame_object_pose_source': str(RAS_DIR / 'visible_flask_pose_track_fits_fast.json'),
    'object_pose_fit_method': 'fast convex-hull silhouette fit; fixed scale; hand not used',
    'object_pose_fit_iou': float(fit['silhouette_hull_iou']),
    'object_pose_translation_delta_from_depth_prior_m': fit['translation_delta_m'],
    'T_camera_from_object': T_cam_obj.tolist(),
    'ras_row': ri,
    'ras_camera_to_world_registered': T_world_cam.tolist(),
    'camera_K_source_pixels': np.loadtxt(MANO / 'moge/cam_K.txt').tolist(),
    'depth_source': str(RAS_DIR / 'ras_raw.npz'),
    'depth_scale_to_metric': scale_floor,
    'scope': 'One source-confirmed right-hand contact frame. AGILE HOI refinement only; no R1 target or physics pair is changed.'
}
(seq / 'source_frame_map.json').write_text(json.dumps(meta, indent=2) + '\n')
(OUT / 'input_manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
print(json.dumps({k:meta[k] for k in ('source_frame','hand_side','hand_fit_marker_residual_mm','same_frame_object_mask_candidate','mask_area_source_px','object_pose_fit_iou','depth_scale_to_metric')},indent=2))
print('pose det',np.linalg.det(T_cam_obj[:3,:3]),'depth mm',int(depth_mm.min()),int(np.median(depth_mm)),int(depth_mm.max()))
