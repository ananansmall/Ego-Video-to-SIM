"""Measure the retargeted RIGHT pad vs the FLASK NECK (where the hand actually grips).

Flask mesh bounds from ep4_mesh_bounds.out: z from 0 to 0.0665 (local), center
offset +0.0333 in grip. In world, the flask object origin is on the bench
(z=0.724 at rest); the neck at 77% of height. We reconstruct the neck world
point = object_origin + R_obj * (0,0,neck_local) and also the mesh centroid
offset. Compare both slots' pads to the neck and to the observed centroid.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

BASE = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
ROOT = BASE / 'examples/egoexplore/ep4/runs/source-small-flask-20261117'
sys.path.insert(0, str(BASE / 'examples/456483158-mobile-grasp/scene_agile'))
from build_paired_scene import svd_gripper_pose
PAD_FWD = 0.0369

ef = torch.load('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt',
                map_location='cpu', weights_only=True, mmap=True)
cam = np.load(ROOT / 'camera/dense/camera_poses_ras.npz')
metric_scale = float(json.loads((ROOT / 'camera/support_depth_probe.json').read_text())['ras_per_ef3r_meter'])
ra_h, ra_w = cam['image_hw']
ef_h, ef_w = ef['root_intrinsics']['image_size_hw']
fs = np.asarray(ef['source_frame_indices'])
idx = np.searchsorted(fs, cam['source_frames'])
assert np.array_equal(fs[idx], cam['source_frames'])
K_ef = np.asarray(ef['hand_projection_K_full'])[idx]

def retarget(slot):
    j = np.asarray(ef['hand_joint_xyz_metric_full'])[idx, slot]
    valid = np.asarray(ef['hand_metric_valid_full'])[idx, slot] & np.asarray(ef['hand_projection_K_valid_full'])[idx]
    filled = np.asarray(ef['hand_missing_fill_full'])[idx, slot]
    pix = j @ K_ef.transpose(0, 2, 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = (pix[..., :2] / pix[..., 2:] + .5) * np.array([ra_w / ef_w, ra_h / ef_h]) - .5
    R_cam = cam['w2c'][:, :3, :3]; t_cam = cam['w2c'][:, :3, 3]
    p = (np.concatenate((uv, np.ones_like(uv[..., :1])), axis=-1) @ np.linalg.inv(cam['intrinsic']).T) * j[..., 2:]
    world = (p - t_cam[:, None, :] / metric_scale) @ R_cam
    valid &= np.isfinite(world).all(axis=(1, 2)) & np.all(j[..., 2] > .05, axis=1)
    pad = np.full((len(valid), 4, 4), np.nan)
    for k in np.flatnonzero(valid):
        try:
            xyz, rot, g = svd_gripper_pose(world[k, 0], world[k, 4], world[k, 8], 'right' if slot == 1 else 'left')
            pad[k] = np.eye(4); pad[k, :3, :3] = rot
            pad[k, :3, 3] = xyz + PAD_FWD * rot[:, 0]
        except (ValueError, np.linalg.LinAlgError):
            valid[k] = False
    return dict(src=fs[idx].copy(), valid=valid, filled=filled, world=world, pad=pad)

s0 = retarget(0); s1 = retarget(1)

pair = np.load(BASE / 'examples/r1_multicontact/runs/five-case-review/round13/ep4/pair/paired_targets.npz', allow_pickle=False)
psf = np.asarray(pair['src_frames'])
pobj = np.asarray(pair['T_world_object'])
# flask mesh: local bounds z 0..0.0665, center offset z +0.0333; neck at 77% height
NECK_FRAC = 0.77
mesh_h = 0.0665
neck_local = mesh_h * NECK_FRAC  # 0.051205
print('neck_local_z (m)=', round(neck_local, 5), ' (source_pair_manifest grasp_center_offset_neck_m=0.0512)')

def pad_to_neck(pad, obj, sf):
    i = min(np.searchsorted(psf, sf), len(psf)-1)
    o = obj[i]
    # neck point in world: o * local (0,0,neck_local)
    neck = o[:3, :3] @ np.array([0.0, 0.0, neck_local]) + o[:3, 3]
    return np.linalg.norm(pad[:3, 3] - neck) * 1000

def pad_to_axis(pad, obj, sf):
    """distance from pad center to the flask's vertical axis (neck)."""
    i = min(np.searchsorted(psf, sf), len(psf)-1)
    o = obj[i]
    axis = o[:3, 2]  # local +z in world
    neck = o[:3, :3] @ np.array([0.0, 0.0, neck_local]) + o[:3, 3]
    v = pad[:3, 3] - neck
    ax = np.dot(v, axis) * axis
    lat = v - ax
    return np.linalg.norm(lat) * 1000

for (name, s) in (('LEFT(0)', s0), ('RIGHT(1)', s1)):
    v = s['valid']
    src = s['src'][v]
    d_neck = np.array([pad_to_neck(s['pad'][k], pobj, s['src'][k]) for k in range(len(s['src'])) if v[k]])
    d_axis = np.array([pad_to_axis(s['pad'][k], pobj, s['src'][k]) for k in range(len(s['src'])) if v[k]])
    d_open = np.array([np.linalg.norm(s['world'][k,8]-s['world'][k,4])*1000 for k in range(len(s['src'])) if v[k]])
    print('\n=== %s: valid=%d ===' % (name, int(v.sum())))
    print('  pad-to-neck mm: p5=%.1f p50=%.1f p95=%.1f min=%.1f' % (
        np.percentile(d_neck,5), np.median(d_neck), np.percentile(d_neck,95), d_neck.min()))
    print('  pad-to-flask-axis(lateral) mm: p5=%.1f p50=%.1f p95=%.1f min=%.1f' % (
        np.percentile(d_axis,5), np.median(d_axis), np.percentile(d_axis,95), d_axis.min()))
    print('  frames pad<25mm from neck:', src[d_neck < 25].tolist()[:90], 'count=', int((d_neck < 25).sum()))
    print('  frames pad<40mm from axis(lateral):', src[d_axis < 40].tolist()[:90], 'count=', int((d_axis < 40).sum()))

for f in (545, 560, 580, 598, 600, 621, 742, 777, 825):
    print('\nF%d:' % f)
    for name, s in (('L', s0), ('R', s1)):
        k = np.searchsorted(s['src'], f)
        if k < len(s['src']) and s['src'][k] == f and s['valid'][k]:
            print('  %s: neck=%.1f mm axis=%.1f mm span=%.1f mm z=%.0f mm fill=%s' % (
                name, pad_to_neck(s['pad'][k], pobj, f), pad_to_axis(s['pad'][k], pobj, f),
                np.linalg.norm(s['world'][k,8]-s['world'][k,4])*1000, s['world'][k,0,2]*1000, s['filled'][k]))
        else:
            print('  %s: invalid' % name)
