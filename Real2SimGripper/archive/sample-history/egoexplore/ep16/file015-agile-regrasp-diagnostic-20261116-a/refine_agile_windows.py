"""Window-table-driven native AGILE contact refinement on the RAS RGB-D map.

Generalises refine_agile_in_scene.py: the AGILE local frame indices map to
source frames through an explicit table (no frame_id*3 assumption), and the
contact losses switch on only inside source-backed contact windows from the
window table (no single PICK->RELEASED range).  Depth constraints stay on
outside contact windows; observation-only windows keep the depth and reprojection
constraints but enable no contact loss (contact cannot be confirmed from
interpolated frames alone).
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

from optimization.config.config import Config
from optimization.optim.hand_optimizer import HandOptimizer
from optimization.optim.object_optimizer import ObjectOptimizer
from optimization.pipelines.trainer import Runner


class SceneHandOptimizer(HandOptimizer):
    def __init__(self, cfg, runner, translations):
        super().__init__(cfg, runner)
        self.translations = torch.as_tensor(translations, dtype=torch.float32, device=runner.device)

    def _initialize_hand_pose(self, frame_id, K, joints_2d, base_R, base_t):
        original_R = self.runner.trainset[frame_id]['mano_global_orient'].reshape(3, 3)
        return self.runner.set_hand_base_pose(
            frame_id, original_R.to(self.runner.device), self.translations[frame_id], compute_mano=True)


class WindowObjectOptimizer(ObjectOptimizer):
    def __init__(self, cfg, runner, windows, frames_map):
        super().__init__(cfg, runner)
        self.windows = windows          # source-backed contact windows
        self.frames_map = frames_map    # {local_index: source_frame}

    def _make_loss_cfg(self, frame_id, iter_id, is_first_frame, optimize_scale, sdf_loss_on):
        result = super()._make_loss_cfg(frame_id, iter_id, is_first_frame,
                                        optimize_scale, sdf_loss_on)
        source_frame = self.frames_map[int(frame_id)]
        during_contact = False
        for w in self.windows:
            if w['start'] <= source_frame < w['end']:
                evidence = w.get('contact_evidence_frames', [])
                if not evidence or source_frame in evidence:
                    during_contact = True
        result.object_depth_loss = self.cfg.object_depth_loss and not during_contact
        result.object_contact_loss &= during_contact
        result.ho_relpose_loss &= during_contact
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--seed-aligned', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--windows', type=Path, required=True,
                        help='window table JSON with source-backed contact windows')
    parser.add_argument('--frames-map', type=Path, required=True,
                        help='JSON {agile_local_index: source_frame}')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    seed_poses = np.load(args.seed_aligned / 'object_poses.npz')
    seed_cam = np.load(args.seed_aligned / 'camera_data.npz')
    seed_ids = np.asarray(seed_cam['prediction_frame_ids'], dtype=int)
    frames_map = {int(k): int(v) for k, v in json.loads(args.frames_map.read_text()).items()}
    local_ids = np.asarray(sorted(frames_map), dtype=int)
    source_ids = np.asarray([frames_map[int(i)] for i in local_ids], dtype=int)

    windows_doc = json.loads(args.windows.read_text())
    contact_windows = []
    supports_by_frame = {}
    for w in windows_doc['windows']:
        if w['window_id'] in windows_doc.get('source_backed_windows', []):
            contact_windows.append(dict(
                window_id=w['window_id'], start=int(w['start']),
                end=int(w['end'] - 1) + 1,
                contact_evidence_frames=sorted(
                    int(f) for f in w.get('anchor_frames', {}).get('contact_evidence_frames', [])
                ) or None,
                hand_side=w.get('hand_side')))
        support = w.get('start_support')
        for f in range(int(w['start']), int(w['end'] - 1) + 1):
            if support and support not in ('待确认', 'n/a (in-hand window)', 'n/a (release window)'):
                supports_by_frame[f] = support

    geometry = json.loads(args.geometry.read_text())
    scale = geometry['scene_scale']
    pair_scale = geometry['agile_camera_scale']
    scene_R = np.asarray(geometry['scene_rotation'])
    scene_t = np.asarray(geometry['scene_translation'])
    vertices = trimesh.load(args.geometry.parent / 'case_metric.obj', force='mesh').vertices
    seed_hand = np.load(args.seed_aligned / 'mano_transforms.npz')
    if 'rotation_matrices' in seed_hand.files and not np.allclose(seed_hand['rotation_matrices'], np.eye(3), atol=1e-6):
        raise ValueError('This WiLoR-locked refinement requires an unchanged seed hand rotation')

    scene = np.load(args.map)
    frames = scene['source_frames']
    depth = scene['depth']
    conf = scene['confidence']
    w2c = scene['w2c']
    camera_to_ras = w2c[:, :3, :3].transpose(0, 2, 1)
    center_ras = -np.einsum('fij,fj->fi', camera_to_ras, w2c[:, :3, 3])
    world_camera_R = scene_R @ camera_to_ras
    world_camera_p = scale * (center_ras @ scene_R.T) + scene_t
    height, width = depth.shape[1:]

    options = json.loads(args.config.read_text())
    options.update(result_dir=str(args.output.resolve()),
                   data_dir=str(Path(options['data_dir']).resolve()),
                   start_frame=0, bidirectional_optimization=False,
                   object_pose_from_last_frame=False,
                   object_contact_loss=True, hand_contact_loss=True, ho_relpose_loss=True,
                   object_depth_loss=True, hand_depth_loss=False, depth_mask_type='intersection',
                   depth_loss_type='huber', contact_from_iter=4, contact_until_iter=50,
                   object_max_iter_first_frame=32, object_max_iter_per_frame=32,
                   hand_max_iter_per_frame=18, align_ho_max_iter=4,
                   object_feature_input_size=384, num_sampled_feature_points=512,
                   compute_feature_every_iter=8, rasterization_faces_per_pixel=8,
                   visualize_optimization=False)
    options['initial_object_scale'] = float(geometry['mesh_scale'])
    cfg = Config(**options)
    runner = Runner(cfg)
    runner_ids = np.asarray(runner.parser.frame_ids, dtype=int)
    if not np.array_equal(runner_ids, local_ids):
        raise ValueError('AGILE data frames must equal the window frames-map local indices')
    map_ix = []
    for sf in source_ids:
        ix = int(np.searchsorted(frames, sf))
        if ix >= len(frames) or frames[ix] != sf:
            raise ValueError(f'Source frame {sf} has no RAS RGB-D observation')
        map_ix.append(ix)
    if not np.array_equal(local_ids, seed_ids):
        raise ValueError('Warm-started object poses must use the same source frames')

    image_height, image_width = runner.parser.rgbd.shape[1:3]
    new_K = np.diag([image_width / width, image_height / height, 1.]) @ scene['K_mean']
    old_K = seed_cam['intrinsic']
    old_poses = seed_poses['object_poses_in_cam'].astype(np.float32)
    hand_t = np.empty_like(seed_hand['translations'])
    old_depth = seed_cam['rgbd'][..., 3]
    estimates = []
    for i, j in enumerate(map_ix):
        rgbd = runner.parser.rgbd[i]
        metric = cv2.resize((scale * depth[j]).astype(np.float32),
                            (image_width, image_height), interpolation=cv2.INTER_LINEAR)
        valid = cv2.resize((conf[j] > 1.5).astype(np.uint8),
                           (image_width, image_height), interpolation=cv2.INTER_NEAREST).astype(bool)
        metric[~valid] = 0.
        rgbd[..., 3] = metric
        source_frame = int(source_ids[i])
        object_mask = runner.parser.object_masks[i] > 0
        hand_mask = runner.parser.hand_masks[i] > 0
        if object_mask.ndim == 3:
            object_mask = object_mask.any(-1)
        if hand_mask.ndim == 3:
            hand_mask = hand_mask.any(-1)
        dynamic = cv2.dilate((object_mask | hand_mask).astype(np.uint8),
                             np.ones((21, 21), dtype=np.uint8)).astype(bool)
        static = ~dynamic & (metric > 0) & (old_depth[i] > 0)
        old_pose = old_poses[i]
        old_center = old_pose[:3, 3].astype(float)
        pixel = old_K @ old_center
        direction = np.linalg.solve(new_K, pixel / pixel[2])
        correction = float(np.median((metric[static] - pair_scale * old_depth[i][static])[::20]))
        depth_seed = pair_scale * old_center[2] + correction
        support = supports_by_frame.get(source_frame)
        if support is not None:
            support_z = geometry['supports'][support]['center'][2]
            rotated_z = (world_camera_R[j] @ old_pose[:3, :3])[2]
            object_min_z = np.min(vertices @ rotated_z)
            depth_seed = ((support_z - object_min_z - world_camera_p[j, 2])
                          / (world_camera_R[j, 2] @ direction))
        if not np.isfinite(depth_seed) or depth_seed <= 0:
            raise ValueError(f'Invalid shared depth initialization at source frame {source_frame}')
        center = direction * depth_seed
        shift = center - pair_scale * old_center
        runner.parser.object_poses_in_cam[i] = old_pose
        runner.parser.object_poses_in_cam[i, :3, 3] = center
        hand_t[i] = pair_scale * seed_hand['translations'][i] + shift
        estimates.append({'source_frame': source_frame,
                          'common_pair_translation_m': shift.tolist(),
                          'static_depth_pixels': int(static.sum()),
                          'support_for_initialization': support,
                          'initial_object_depth_m': float(depth_seed)})
    runner.parser.mano_transforms['scales'] = float(seed_hand['scales']) * pair_scale
    runner.parser.K = new_K
    scene_input = dict(scene_map=str(args.map.resolve()), camera_K=new_K.tolist(),
                       depth_scale=float(scale), anchor_initialization=estimates,
                       frames_map={str(k): int(v) for k, v in frames_map.items()},
                       contact_windows=contact_windows)
    (args.output / 'scene_input.json').write_text(json.dumps(scene_input, indent=2) + '\n')
    runner.hand_optimizer = SceneHandOptimizer(cfg, runner, hand_t)
    runner.object_optimizer = WindowObjectOptimizer(cfg, runner, contact_windows, frames_map)
    runner.train()
    result_hash = hashlib.sha256((args.output / 'scene_input.json').read_bytes()).hexdigest()[:16]
    print('window AGILE refinement done, scene_input hash', result_hash, flush=True)


if __name__ == '__main__':
    main()
