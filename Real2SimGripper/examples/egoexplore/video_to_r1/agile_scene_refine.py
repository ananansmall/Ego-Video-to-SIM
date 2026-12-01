"""Shared AGILE hand/object scene refinement with depth supervision kept on.

Why this module exists (round2 five-case review, divergence-456):
`refine_agile_in_scene.py` in the 456 sample branch disabled `object_depth_loss`
during the whole grasp phase (`and not during_grasp`) and ran with
`hand_depth_loss=False` throughout.  With only 2D mask / relative-pose /
contact losses left, the hand+object pair slid along the viewing ray towards
the camera: the first anchor without depth supervision (F75, PICK starts at
F71) already measured −358 mm object depth against the RAS scene and −300 mm
for the thumb, and the drift kept growing through carry (−892 mm at F135).

Fix (evidence-based, minimal):
  * object depth supervision stays ON in every phase — the object is the only
    absolute metric anchor (RAS/VGGT depth at its pixels) and it sits on a
    reconstructed support outside contact, where the previous config agreed
    with the scene to within ±24 mm;
  * hand depth supervision is enabled ONLY inside the PICK phase
    (hand-on-object/support contact, where the RAS depth at hand pixels
    measures the contact surface the hand actually touches).  Outside contact
    the hand hovers above surfaces and the RAS depth there reads background,
    which was measured at −65..−277 mm pre-grasp — supervising that would
    inject a bias, so 2D + relative-pose losses keep governing those frames.

Everything else (seed depth initialization, camera mapping, CLI) is unchanged
from the sample script this module replaces; sample branches now delegate here.
"""
import argparse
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
    """Hand optimizer with the grasp-contact depth gate (see module docstring)."""

    def __init__(self, cfg, runner, translations, hand_depth_frames=None):
        super().__init__(cfg, runner)
        self.translations = torch.as_tensor(translations, dtype=torch.float32, device=runner.device)
        # hand_depth_frames: (start, end) in *source frames* where hand depth
        # supervision is trustworthy (hand touching object/support).  None
        # keeps the config value verbatim.
        self.hand_depth_frames = hand_depth_frames

    def _initialize_hand_pose(self, frame_id, K, joints_2d, base_R, base_t):
        # The seed's saved transform is relative to the original WiLoR
        # rotation. The native optimizer consumes the composed rotation.
        original_R = self.runner.trainset[frame_id]['mano_global_orient'].reshape(3, 3)
        return self.runner.set_hand_base_pose(
            frame_id, original_R.to(self.runner.device), self.translations[frame_id], compute_mano=True)

    def _make_loss_cfg(self, is_first_frame, sdf_loss_on):
        result = super()._make_loss_cfg(is_first_frame, sdf_loss_on)
        if self.hand_depth_frames is not None:
            source_frame = self.runner.get_actual_frame_id(self._current_frame_id) * 3
            start, end = self.hand_depth_frames
            in_pick = start <= source_frame < end
            result.hand_depth_loss = self.cfg.hand_depth_loss and in_pick
        return result

    def train_one_frame(self, frame_id, *args, **kwargs):
        self._current_frame_id = frame_id
        return super().train_one_frame(frame_id, *args, **kwargs)


class SceneObjectOptimizer(ObjectOptimizer):
    """Object optimizer with depth supervision kept on through the grasp."""

    def __init__(self, cfg, runner, phase):
        super().__init__(cfg, runner)
        self.phase = phase

    def _make_loss_cfg(self, frame_id, iter_id, is_first_frame, optimize_scale, sdf_loss_on):
        result = super()._make_loss_cfg(frame_id, iter_id, is_first_frame,
                                        optimize_scale, sdf_loss_on)
        source_frame = self.runner.get_actual_frame_id(frame_id)*3
        start, end = self.phase
        during_grasp = start <= source_frame < end
        # FIX: depth supervision no longer switches off during the grasp.  The
        # object keeps its absolute metric anchor; contact / relative-pose
        # losses stay confined to the confirmed contact window as before.
        result.object_depth_loss = self.cfg.object_depth_loss
        result.object_contact_loss &= during_grasp
        result.ho_relpose_loss &= during_grasp and source_frame-15 >= start
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--seed-aligned', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--phases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seed_poses = np.load(args.seed_aligned/'object_poses.npz')
    seed_cam = np.load(args.seed_aligned/'camera_data.npz')
    seed_ids = np.asarray(seed_cam['prediction_frame_ids'], dtype=int)
    geometry = json.loads(args.geometry.read_text())
    scale = geometry['scene_scale']
    pair_scale = geometry['agile_camera_scale']
    scene_R = np.asarray(geometry['scene_rotation'])
    scene_t = np.asarray(geometry['scene_translation'])
    vertices = trimesh.load(args.geometry.parent/'case_metric.obj', force='mesh').vertices
    seed_hand = np.load(args.seed_aligned/'mano_transforms.npz')
    if not np.allclose(seed_hand['rotation_matrices'], np.eye(3), atol=1e-6):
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
    phases = json.loads(args.phases.read_text())['states']
    contact_range = (phases['PICK'][0], phases['RELEASED'][0])
    # Hand depth supervision window: the PICK phase, where the hand is in
    # measurable contact with the object / its support.
    hand_depth_range = (phases['PICK'][0], phases['LIFT'][0])

    options = json.loads(args.config.read_text())
    options.update(result_dir=str(args.output.resolve()),
                   data_dir=str(Path(options['data_dir']).resolve()),
                   start_frame=0, bidirectional_optimization=False,
                   object_pose_from_last_frame=False,
                   object_contact_loss=True, hand_contact_loss=True, ho_relpose_loss=True,
                   object_depth_loss=True, hand_depth_loss=True, depth_mask_type='intersection',
                   depth_loss_type='huber', contact_from_iter=4, contact_until_iter=50,
                   object_max_iter_first_frame=32, object_max_iter_per_frame=32,
                   hand_max_iter_per_frame=18, align_ho_max_iter=4,
                   object_feature_input_size=384, num_sampled_feature_points=512,
                   compute_feature_every_iter=8, rasterization_faces_per_pixel=8,
                   visualize_optimization=False)
    # Seed at the baseline's texture mesh scale in the new metric world.
    options['initial_object_scale'] = float(geometry['mesh_scale'])
    cfg = Config(**options)
    runner = Runner(cfg)
    ids = np.asarray(runner.parser.frame_ids, dtype=int)
    map_ix = np.searchsorted(frames, ids*3)
    if np.any(map_ix >= len(frames)) or not np.array_equal(frames[map_ix], ids*3):
        raise ValueError('Every AGILE anchor needs a RAS RGB-D observation')
    if not np.array_equal(ids, seed_ids):
        raise ValueError('Warm-started object poses must use the same original source frames')
    image_height, image_width = runner.parser.rgbd.shape[1:3]
    new_K = np.diag([image_width/width, image_height/height, 1.]) @ scene['K_mean']
    old_K = seed_cam['intrinsic']
    old_poses = seed_poses['object_poses_in_cam'].astype(np.float32)
    estimates = []
    hand_t = np.empty_like(seed_hand['translations'])
    old_depth = seed_cam['rgbd'][..., 3]
    for i, j in enumerate(map_ix):
        rgbd = runner.parser.rgbd[i]
        metric = cv2.resize((scale*depth[j]).astype(np.float32),
                            (image_width, image_height), interpolation=cv2.INTER_LINEAR)
        valid = cv2.resize((conf[j] > 1.5).astype(np.uint8),
                           (image_width, image_height), interpolation=cv2.INTER_NEAREST).astype(bool)
        metric[~valid] = 0.
        rgbd[..., 3] = metric
        source_frame = int(ids[i]*3)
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
        direction = np.linalg.solve(new_K, pixel/pixel[2])
        correction = float(np.median((metric[static] - pair_scale*old_depth[i][static])[::20]))
        depth_seed = pair_scale*old_center[2] + correction
        support = ('table' if source_frame < contact_range[0]
                   else 'chair' if source_frame >= contact_range[1] else None)
        if support is not None:
            support_z = geometry['supports'][support]['center'][2]
            rotated_z = (world_camera_R[j] @ old_pose[:3, :3])[2]
            object_min_z = np.min(vertices @ rotated_z)
            depth_seed = ((support_z - object_min_z - world_camera_p[j, 2])
                          / (world_camera_R[j, 2] @ direction))
            seed_kind = f'{support}_plane'
        else:
            # FIX (round2, measured): the seed run's own grasp-phase object
            # depth is unreliable (0.27-0.45 m against the RAS scene 0.62-0.65 m
            # at F75+), and the static-pixel correction cannot repair a dynamic
            # object. Seed the grasp-phase anchors from the scene depth observed
            # at the object mask instead; the intersection-mask depth loss
            # cannot recover from a badly seeded frame (rendered(observed)
            # overlap collapses once the object slides along the ray).
            grasp_pixels = object_mask & (metric > 0)
            if int(grasp_pixels.sum()) >= 200:
                depth_seed = float(np.median(metric[grasp_pixels][::7]))
                seed_kind = 'object_mask_scene_depth'
            else:
                seed_kind = 'seed_static_correction'
        if not np.isfinite(depth_seed) or depth_seed <= 0:
            raise ValueError(f'Invalid shared depth initialization at source frame {source_frame}')
        center = direction * depth_seed
        shift = center - pair_scale*old_center
        runner.parser.object_poses_in_cam[i] = old_pose
        runner.parser.object_poses_in_cam[i, :3, 3] = center
        hand_t[i] = pair_scale*seed_hand['translations'][i] + shift
        estimates.append({'source_frame': source_frame,
                          'common_pair_translation_m': shift.tolist(),
                          'static_depth_pixels': int(static.sum()),
                          'support_for_initialization': support,
                          'seed_kind': seed_kind,
                          'initial_object_depth_m': float(depth_seed)})
    runner.parser.mano_transforms['scales'] = float(seed_hand['scales'])*pair_scale
    runner.parser.K = new_K
    (args.output/'scene_input.json').write_text(json.dumps({
        'scene_map': str(args.map.resolve()), 'camera_K': new_K.tolist(),
        'depth_scale': float(scale), 'anchor_initialization': estimates,
        'contact_source_frame_range': list(contact_range),
        'hand_depth_source_frame_range': list(hand_depth_range),
        'loss_schedule': {'object_depth_loss': 'all phases (fixed; was off during grasp)',
                          'hand_depth_loss': 'PICK phase only (gated in SceneHandOptimizer)'}},
        indent=2)+'\n')
    runner.hand_optimizer = SceneHandOptimizer(cfg, runner, hand_t, hand_depth_range)
    runner.object_optimizer = SceneObjectOptimizer(cfg, runner, contact_range)
    runner.train()


if __name__ == '__main__':
    main()
