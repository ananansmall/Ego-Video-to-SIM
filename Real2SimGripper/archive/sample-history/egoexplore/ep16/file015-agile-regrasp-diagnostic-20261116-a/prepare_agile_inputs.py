from pathlib import Path
import json
import shutil
import cv2
import numpy as np
import imageio.v2 as imageio

run = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/file015-agile-regrasp-diagnostic-20261116-a')
repo = Path('/cto_studio/linzhengan/mano_ws/AGILE')
legacy = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/file015-contact-r1.4VoGeD/agile_data')
paired = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/paired-followup')
frames = [4326, 4338]
raw_indices = [1, 2]
seq = run / 'seq_native'
seed = run / 'seed_aligned'
for d in [seq/'rgb', seq/'moge/depth', seq/'moge/intrinsics', seq/'mask/hand', seq/'mask/object', seq/'wilor_raw', seq/'object_pose/ob_in_cam', seq/'object_pose/scales', seed]:
    d.mkdir(parents=True, exist_ok=True)

metadata = json.loads((paired/'moge_exact/export_metadata.json').read_text())
moge_index = {int(x['source'][1:7]): int(x['output'][:5]) for x in metadata['frames']}
raw = run/'seq/wilor_raw_ef3r_right'
for field in ['mano_verts', 'mano_joints', 'mano_joints_2d', 'mano_global_orient', 'mano_hand_pose', 'mano_betas', 'mano_masks']:
    values = np.load(raw/(field + '.npz'), allow_pickle=True)[field]
    np.savez_compressed(seq/'wilor_raw'/(field + '.npz'), **{field: values[raw_indices]})
source_k = np.loadtxt(legacy/'cam_K_source.txt').astype(np.float32)
trace = np.load(paired.parent/'stage0-replay/stage0_trace.npz')
trace_ids = trace['src_frames']
K_moge = np.loadtxt(paired/'moge_exact/cam_K.txt').astype(np.float32)
K_full = np.diag([1920/720, 970/368, 1.0]).astype(np.float32) @ K_moge
np.savetxt(seq/'moge/cam_K.txt', K_full, fmt='%.8f')

rgbd = []
object_poses = []
for i, (source_frame, raw_index) in enumerate(zip(frames, raw_indices)):
    rgb_src = run/'seq/rgb'/f'{raw_index:05d}.jpg'
    rgb_dst = seq/'rgb'/f'{i:06d}.jpg'
    shutil.copy2(rgb_src, rgb_dst)
    rgb = imageio.imread(rgb_dst).astype(np.float32)
    h, w = rgb.shape[:2]

    depth_index = moge_index[source_frame]
    depth_path = paired/'moge_exact/depth'/f'{depth_index:05d}.png'
    depth_low = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_low is None:
        raise FileNotFoundError(depth_path)
    depth_mm = cv2.resize(depth_low, (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(seq/'moge/depth'/f'{i:06d}.png'), depth_mm)
    np.savetxt(seq/'moge/intrinsics'/f'{i:06d}.txt', K_full, fmt='%.8f')
    rgbd.append(np.concatenate([rgb, depth_mm.astype(np.float32)[..., None] / 1000.0], axis=-1))

    object_mask_path = paired/'identity_sam3_full_windows'/f'F{source_frame:06d}_id0000.png'
    object_mask = cv2.imread(str(object_mask_path), cv2.IMREAD_GRAYSCALE)
    if object_mask is None:
        raise FileNotFoundError(object_mask_path)
    object_mask = cv2.resize(object_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(seq/'mask/object'/f'{i:06d}.png'), object_mask)

    mano_masks = np.load(raw/'mano_masks.npz', allow_pickle=True)['mano_masks']
    hand_mask = np.asarray(mano_masks[raw_index]).astype(np.uint8)
    if hand_mask.ndim != 2 or int(hand_mask.sum()) == 0:
        raise ValueError(f'WiLoR right-hand mask missing at source frame {source_frame}')
    if hand_mask.shape != (h, w):
        hand_mask = cv2.resize(hand_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(seq/'mask/hand'/f'{i:06d}.png'), hand_mask * 255)

    source_index = int(np.where(trace_ids == source_frame)[0][0])
    if not trace['object_observed'][source_index] or not trace['object_visible'][source_index]:
        raise ValueError(f'Stage0 object pose is not observed and visible at {source_frame}')
    camera_to_world = trace['T_world_source_camera'][source_index]
    object_to_world = trace['T_world_object'][source_index]
    pose = (np.linalg.inv(camera_to_world) @ object_to_world).astype(np.float32)
    object_poses.append(pose)
    np.savetxt(seq/'object_pose/ob_in_cam'/f'{i:06d}.txt', pose, fmt='%.8f')

    mask_pixels = int((object_mask > 0).sum())
    (run/f'frame_{source_frame}_input.json').write_text(json.dumps({
        'local_frame': i, 'source_frame': source_frame,
        'moge_depth_file': str(depth_path), 'moge_depth_size': list(depth_low.shape),
        'sam3_object_mask_file': str(object_mask_path), 'object_mask_pixels': mask_pixels,
        'wilor_raw_frame': raw_index, 'right_hand_mask_pixels': int(hand_mask.sum()),
        'stage0_trace_index': source_index, 'stage0_object_observed': True,
        'stage0_object_visible': True,
    }, indent=2) + '\n')

np.savez_compressed(seed/'camera_data.npz', rgbd=np.stack(rgbd).astype(np.float32),
                    intrinsic=source_k, prediction_frame_ids=np.arange(len(frames), dtype=np.int64),
                    cam_c2w=np.repeat(np.eye(4, dtype=np.float32)[None], len(frames), axis=0))
np.savez_compressed(seed/'object_poses.npz', object_poses_in_cam=np.stack(object_poses))
shutil.copy2(legacy/'seed_aligned/geometry.json', seed/'geometry.json')
for name in ['case_metric.obj', 'material.mtl', 'material_0.png']:
    shutil.copy2(legacy/'seed_aligned'/name, seed/name)
mesh_scale = json.loads((seed/'geometry.json').read_text())['mesh_scale']
hand_transform_path = seq/'hand_processed/mano_transforms.npz'
if hand_transform_path.is_file():
    hand_transform = np.load(hand_transform_path)
    np.savez_compressed(seed/'mano_transforms.npz', translations=hand_transform['translations'],
                        rotations=hand_transform['rotations'], scales=hand_transform['scales'])
shutil.copy2(seed/'case_metric.obj', seq/'object_pose/original_mesh.obj')
shutil.copy2(seed/'material.mtl', seq/'object_pose/material.mtl')
shutil.copy2(seed/'material_0.png', seq/'object_pose/material_0.png')
np.savetxt(seq/'object_pose/scales/unified_scale.txt', [mesh_scale], fmt='%.8f')

config = json.loads((legacy/'config_ep16.json').read_text())
config['data_dir'] = str(seq)
config['result_dir'] = str(run/'agile_result')
config['mano_model_path'] = str(repo/'data/MANO')
config['optimize_object_scale'] = False
(run/'config_ep16.json').write_text(json.dumps(config, indent=2) + '\n')
(run/'frames_map.json').write_text(json.dumps({'0': frames[0], '1': frames[1]}, indent=2) + '\n')
window_id = 'regrasp_visual_contact_diagnostic'
(run/'windows_entry.json').write_text(json.dumps({
    'source_backed_windows': [window_id],
    'windows': [{
        'window_id': window_id, 'start': 4326, 'end': 4339, 'hand_side': 'right',
        'anchor_frames': {'contact_evidence_frames': [4326, 4338]},
    }],
}, indent=2) + '\n')
print(json.dumps({'seq': str(seq), 'seed': str(seed), 'frames': frames,
                  'K_moge_full': K_full.tolist(), 'K_seed_source': source_k.tolist(),
                  'mesh_scale': mesh_scale,
                  'wilor_raw_frames': raw_indices,
                  'hand_mask_pixels': [int(cv2.imread(str(seq/'mask/hand'/f'{i:06d}.png'), 0).sum()/255) for i in range(2)],
                  'object_mask_pixels': [int(cv2.imread(str(seq/'mask/object'/f'{i:06d}.png'), 0).sum()/255) for i in range(2)]}, indent=2))
