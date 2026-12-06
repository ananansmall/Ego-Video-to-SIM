"""Build the frozen Stage 0 trace and manifest from a sample config.

The sample directory provides only input configuration, source evidence and run
artifacts; frame numbers, object identity, supports, stance and grasp pose are
read from the sample data referenced by the config.  This module owns the
stage0_trace.npz schema consumed by scripts/stage0_render.py and
scripts/unified_trajectory_report.py.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

TRACE_KEYS = ("src_frames", "video_fps", "playback_fps", "base_se2", "T_world_pad",
              "grip", "T_world_object", "object_visible")
FLAG_KEYS = ("hand_observed", "hand_filled", "object_observed", "object_filled",
             "object_unavailable")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo):
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def base_from_camera(t_c2w, R_c2w, pad_xy, sigma, offset_back):
    """Stance reference from the reconstructed wearer camera: smoothed camera xy,
    heading facing the observed hand, offset back along the heading (same rule as
    ep16 build_stage0_trace)."""
    base_xy = gaussian_filter1d(t_c2w[:, :2], sigma=sigma, axis=0, mode='nearest')
    ray = pad_xy - base_xy
    forward = R_c2w[:, :2, 2]
    short = np.linalg.norm(ray, axis=1) < .10
    ray[short] = forward[short]
    yaw = gaussian_filter1d(np.unwrap(np.arctan2(ray[:, 1], ray[:, 0])), sigma=sigma, mode='nearest')
    base_xy -= offset_back * np.column_stack([np.cos(yaw), np.sin(yaw)])
    return np.column_stack([base_xy, yaw])


def _as_bool(values, label):
    values = np.asarray(values)
    if values.dtype == bool:
        return values
    if values.dtype.kind in 'iuf':
        return values.astype(float) > .5
    raise ValueError(f'{label}: expected a boolean flag array')


def validate_trace(t):
    """Shared stage0_trace.npz validation (strict shapes, finiteness, frames)."""
    required = TRACE_KEYS + ('hand_observed', 'object_observed')
    missing = [k for k in required if k not in t]
    if missing:
        raise ValueError(f'trace missing {missing}')
    n = len(t['src_frames'])
    if n < 1 or t['src_frames'].dtype.kind not in 'iu' or not np.isfinite(t['src_frames']).all() \
            or np.any(t['src_frames'] < 0) or np.any(t['src_frames'][1:] <= t['src_frames'][:-1]):
        raise ValueError('src_frames must be nonempty, finite, and strictly increasing integers')
    for key, shape in (('base_se2', (n, 3)), ('T_world_pad', (n, 4, 4)), ('grip', (n, 2)),
                       ('T_world_object', (n, 4, 4)), ('object_visible', (n,)),
                       ('hand_observed', (n,)), ('object_observed', (n,))):
        if t[key].shape != shape:
            raise ValueError(f'{key} shape {t[key].shape}, expected {shape}')
    if not np.isfinite(float(t['video_fps'])) or not np.isfinite(float(t['playback_fps'])) \
            or min(float(t['video_fps']), float(t['playback_fps'])) <= 0:
        raise ValueError('video_fps and playback_fps must be positive')
    for key in ('base_se2', 'T_world_pad', 'grip', 'T_world_object'):
        if not np.isfinite(t[key]).all():
            raise ValueError(f'{key} contains non-finite values')
    if np.any(t['grip'] < 0) or np.any(t['grip'] > 0.05):
        raise ValueError('physical finger positions must be in [0, 0.05] metres')
    for key in ('object_visible', 'hand_observed', 'object_observed'):
        t[key] = _as_bool(t[key], key)
    t['hand_filled'] = ~t['hand_observed']
    t['object_filled'] = t['object_visible'] & ~t['object_observed']
    t['object_unavailable'] = ~t['object_visible']
    # Bimanual extension (additive): the executor's optional co-timed left arm
    # (T_world_pad_left / left_pad_valid / grip_left, replay_multicontact.py package
    # contract) plus per-side observation masks. Invalid rows may hold NaN; every
    # valid row must be finite, and non-finite rows must be labelled missing.
    if 'T_world_pad_left' in t:
        if t['T_world_pad_left'].shape != (n, 4, 4):
            raise ValueError(f"T_world_pad_left shape {t['T_world_pad_left'].shape}, expected {(n, 4, 4)}")
        if 'left_pad_valid' not in t:
            t['left_pad_valid'] = np.isfinite(t['T_world_pad_left']).all(axis=(1, 2))
        t['left_pad_valid'] = _as_bool(t['left_pad_valid'], 'left_pad_valid')
        finite = np.isfinite(t['T_world_pad_left']).all(axis=(1, 2))
        if np.any(t['left_pad_valid'] & ~finite):
            raise ValueError('left_pad_valid must label finite left poses on the same timeline')
        if 'grip_left' in t:
            if t['grip_left'].shape != (n, 2):
                raise ValueError(f"grip_left shape {t['grip_left'].shape}, expected {(n, 2)}")
            if np.any(~np.isfinite(t['grip_left'][t['left_pad_valid']])):
                raise ValueError('grip_left must have two finite joint targets on each valid left row')
            if np.any((t['grip_left'] < 0) | (t['grip_left'] > 0.05)):
                raise ValueError('physical left finger positions must be in [0, 0.05] metres')
        if 'hand_observed_left' in t:
            t['hand_observed_left'] = _as_bool(t['hand_observed_left'], 'hand_observed_left')
        else:
            t['hand_observed_left'] = t['left_pad_valid'].copy()
        if 'hand_filled_left' in t:
            t['hand_filled_left'] = _as_bool(t['hand_filled_left'], 'hand_filled_left')
        else:
            t['hand_filled_left'] = t['left_pad_valid'] & ~t['hand_observed_left']
        if 'hand_missing_left' in t:
            t['hand_missing_left'] = _as_bool(t['hand_missing_left'], 'hand_missing_left')
        else:
            t['hand_missing_left'] = ~finite
        if np.any(t['hand_observed_left'] & t['hand_missing_left']):
            raise ValueError('hand_observed_left and hand_missing_left conflict')
        if np.any(~finite & ~t['hand_missing_left']):
            raise ValueError('non-finite left rows must be labelled hand_missing_left')
    return t


PATH_KEYS = ('video', 'asset_package', 'source_cameras', 'pair_npz', 'trace_npz', 'scene_points', 'asset_dir', 'geometry',
             'object_mesh', 'provenance', 'calibration_reference')


def load_config(path, repo):
    config = json.loads(Path(path).read_text())
    def walk(node):
        if isinstance(node, dict):
            out = {}
            for key, value in node.items():
                if key in PATH_KEYS and isinstance(value, str):
                    candidate = Path(value)
                    out[key] = str(candidate if candidate.is_absolute() else repo / candidate)
                else:
                    out[key] = walk(value)
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node
    return walk(config)


def build_trace(config):
    """Assemble the validated trace dict plus per-field provenance."""
    if 'trace_npz' in config.get('retarget', {}):
        source = config['retarget']['trace_npz']
        with np.load(source, allow_pickle=False) as z:
            t = {k: z[k] for k in z.files}
        provenance = {'kind': 'frozen_trace', 'trace_npz': source,
                      'trace_sha256': sha256(source)}
        if 'object_id' in config['retarget']:
            t['object_ids'] = np.full(len(t['src_frames']), config['retarget']['object_id'])
    else:
        mapping = config['retarget']
        source = mapping['pair_npz']
        with np.load(source, allow_pickle=False) as z:
            available = set(z.files)
            absent = [k for k in (mapping['map'].values()) if k not in available]
            if absent:
                raise ValueError(f'{source}: pair is missing keys {absent}')
            n = len(z['src_frames'])
            frames = np.asarray(z['src_frames'])
            t = {
                'src_frames': frames,
                'video_fps': np.asarray(z[mapping.get('video_fps', 'video_fps')]),
                'T_world_pad': np.asarray(z[mapping['map']['T_world_pad']], float),
                'grip': np.asarray(z[mapping['map']['grip']], float),
                'T_world_object': np.asarray(z[mapping['map']['T_world_object']], float),
                'hand_observed': _as_bool(z[mapping['map']['hand_observed']], 'hand_observed'),
            }
            visible_key = mapping['map'].get('object_visible')
            t['object_visible'] = _as_bool(z[visible_key], 'object_visible') if visible_key \
                else np.ones(n, bool)
            anchors = mapping['map'].get('object_observed_anchors')
            if anchors is not None:
                anchor_frames = np.atleast_1d(np.asarray(z[anchors]).ravel())
                t['object_observed'] = np.isin(frames, anchor_frames)
                t['object_depth_anchors'] = anchor_frames.astype(int)
            else:
                observed_key = mapping['map'].get('object_observed')
                t['object_observed'] = _as_bool(z[observed_key], 'object_observed') if observed_key \
                    else t['object_visible'].copy()
            for extra in ('grip_states', 'grip_state_names',
                          'spatial_geometry_sha256', 'spatial_scale_factor'):
                if extra in z.files:
                    t[extra] = z[extra]
            # Bimanual pass-through (additive): the optional co-timed left arm of the
            # executor package contract plus its per-side observation masks.
            left_map = mapping['map'].get('T_world_pad_left')
            if left_map:
                if left_map not in available:
                    raise ValueError(f'{source}: pair is missing keys {[left_map]}')
                t['T_world_pad_left'] = np.asarray(z[left_map], float)
                for trace_key in ('left_pad_valid', 'grip_left', 'hand_observed_left',
                                  'hand_filled_left', 'hand_missing_left'):
                    pair_key = mapping['map'].get(trace_key, trace_key)
                    if pair_key in available:
                        t[trace_key] = z[pair_key]
            stride = int(mapping.get('stride', 1))
            if stride < 1:
                raise ValueError('retarget.stride must be >= 1')
            t['playback_fps'] = float(t['video_fps']) / stride
            camera = config.get('base', {}).get('from_camera')
            if camera:
                t['base_se2'] = base_from_camera(
                    np.asarray(z[camera['t_c2w']], float), np.asarray(z[camera['R_c2w']], float),
                    t['T_world_pad'][:, :2, 3], float(camera.get('smooth_sigma', 1.6)),
                    float(camera.get('offset_back_m', .12)))
            explicit = config.get('base', {}).get('base_se2')
            if explicit is not None and 'base_se2' not in t:
                t['base_se2'] = np.asarray(explicit, float).reshape(n, 3)
            base_map = mapping['map'].get('base_se2')
            if base_map and 'base_se2' not in t:
                if base_map not in available:
                    raise ValueError(f'{source}: pair is missing keys {[base_map]}')
                t['base_se2'] = np.asarray(z[base_map], float).reshape(n, 3)
        provenance = {'kind': 'retarget_pair', 'pair_npz': source,
                      'pair_sha256': sha256(source),
                      'field_map': {k: v for k, v in mapping['map'].items()}}
    object_track = config.get('retarget', {}).get('object_track')
    if object_track:
        object_path = object_track['pair_npz']
        with np.load(object_path, allow_pickle=False) as obj:
            object_frames = obj['src_frames']
            if (object_frames.ndim != 1 or object_frames.dtype.kind not in 'iu'
                    or np.any(object_frames[1:] <= object_frames[:-1])):
                raise ValueError(f'{object_path}: invalid object source frames')
            _, target_rows, object_rows = np.intersect1d(
                t['src_frames'], object_frames, return_indices=True)
            if not len(target_rows):
                raise ValueError(f'{object_path}: object and retarget source frames do not overlap')
            if 'source_video_sha256' in obj:
                video = config.get('video')
                if not video or sha256(video) != obj['source_video_sha256'].item():
                    raise ValueError(f'{object_path}: independent object track source video mismatch')
            if 'object_ids' in obj or 'source_object_poses_sha256' in obj:
                expected_ids = t.get('object_ids')
                if expected_ids is None and config['retarget'].get('object_id'):
                    expected_ids = np.full(len(t['src_frames']), config['retarget']['object_id'])
                if ('object_ids' not in obj or obj['object_ids'].shape != object_frames.shape
                        or expected_ids is None or not np.array_equal(obj['object_ids'][object_rows],
                                                                      expected_ids[target_rows])):
                    raise ValueError(f'{object_path}: independent object track object ID mismatch')
            t['T_world_object'] = np.repeat(np.eye(4)[None], len(t['src_frames']), axis=0)
            t['T_world_object'][target_rows] = obj['T_world_object'][object_rows]
            t['object_visible'] = np.isin(t['src_frames'], object_frames)
            t['object_observed'] = t['object_visible'] & np.isin(
                t['src_frames'], obj['source_anchor_frames'])
            t['object_depth_anchors'] = t['src_frames'][t['object_observed']]
        provenance['object_track'] = {'pair_npz': object_path, 'pair_sha256': sha256(object_path),
                                      'shared_source_frame_rows': int(len(target_rows))}
    validate_trace(t)
    if 'object_ids' not in t and config.get('retarget', {}).get('object_id'):
        t['object_ids'] = np.full(len(t['src_frames']), config['retarget']['object_id'])
    return t, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='sample input configuration JSON')
    parser.add_argument('--out', required=True, help='output directory (…/stage0)')
    parser.add_argument('--repo', default=str(Path(__file__).resolve().parents[3]))
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    config = load_config(args.config, repo)
    t, provenance = build_trace(config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from stage0_spatial import load_source_cameras, prepare_scaled_assets
    if config.get("base", {}).get("yaw_convention"):
        t["base_yaw_convention"] = np.array(config["base"]["yaw_convention"])
    cameras = config.get("source_cameras")
    if cameras:
        poses, mask, metric = load_source_cameras(
            cameras, t["src_frames"], sha256(config["video"]), spatial=t)
        t["head_reference_pose"], t["head_reference_valid"] = poses, mask
        # Only treat registered metric data as this package's world when that alignment is explicit.
        t["head_reference_world"] = np.array(metric and bool(config.get("source_cameras_in_r1_world", False)))
    if config.get("scene_scale"):
        provenance["spatial_normalization"] = prepare_scaled_assets(t, config["scene_scale"], out / "spatial_assets")
    video = config.get('video')
    video_digest = sha256(video) if video and Path(video).is_file() else None
    if video_digest:
        if 'source_video_sha256' in t and t['source_video_sha256'].item() != video_digest:
            raise ValueError('Stage 0 source video differs from input trace')
        t['source_video_sha256'] = np.array(video_digest)
    np.savez_compressed(out / 'stage0_trace.npz', **t)
    frames = t['src_frames']
    manifest = {
        'source_video': video,
        'source_video_sha256': video_digest,
        'git_commit': git_commit(repo),
        'schema': 'stage0_trace_v1',
        'frame_mapping': {'first': int(frames[0]), 'last': int(frames[-1]), 'rows': int(len(frames)),
                          'video_fps': float(t['video_fps']), 'playback_fps': float(t['playback_fps']),
                          'source_frames_are_sampled': bool(np.any(np.diff(frames) != 1))},
        'retarget': provenance,
        'flags': {key: int(np.asarray(t[key]).sum()) for key in FLAG_KEYS},
        'segments': {'names': [str(s) for s in t['grip_state_names']],
                     'counts': np.bincount(t['grip_states'], minlength=len(t['grip_state_names'])).tolist()}
                     if {'grip_states', 'grip_state_names'} <= t.keys() else None,
        'gravity': config.get('gravity'),
        'assets': {'scene': config.get('scene'), 'object_mesh': config.get('object_mesh'),
                   'object_mesh_sha256': sha256(config['object_mesh'])
                   if config.get('object_mesh') and Path(config['object_mesh']).is_file() else None},
        'trace': str((out / 'stage0_trace.npz').resolve()),
    }
    if config.get('provenance') and Path(config['provenance']).is_file():
        manifest['provenance'] = json.loads(Path(config['provenance']).read_text())
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'rows': int(len(frames)), 'flags': manifest['flags'],
                      'first': manifest['frame_mapping']['first'],
                      'last': manifest['frame_mapping']['last']}, indent=2))


if __name__ == '__main__':
    main()
