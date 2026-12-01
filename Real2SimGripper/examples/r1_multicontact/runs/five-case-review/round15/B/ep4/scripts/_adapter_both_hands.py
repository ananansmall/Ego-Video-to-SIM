"""Re-run the ep4 public adapter for BOTH EF3R hand slots.

Reproduces retarget_right_wrist_on_ras.py exactly for slot1 (right) and applies
the identical transform to slot0 (left), then measures each slot's retargeted
gripper pad against the ep4_small_source_flask object target in the RAS world.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

BASE = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
ROOT = BASE / 'examples/egoexplore/ep4/runs/source-small-flask-20261117'
sys.path.insert(0, str(BASE / 'examples/456483158-mobile-grasp/scene_agile'))
from build_paired_scene import svd_gripper_pose
PAD_FWD = 0.0369  # gripper_link -> pad center along +x (robotwin_r1_duck_grasp.py:68; docs 22 §3 ~36.9mm)

ef = torch.load('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt',
                map_location='cpu', weights_only=True, mmap=True)
cam = np.load(ROOT / 'camera/dense/camera_poses_ras.npz')
metric_scale = float(json.loads((ROOT / 'camera/support_depth_probe.json').read_text())['ras_per_ef3r_meter'])
ra_h, ra_w = cam['image_hw']
ef_h, ef_w = ef['root_intrinsics']['image_size_hw']
fs = np.asarray(ef['source_frame_indices'])
clock = np.asarray(ef['timestamps_sec'])
idx = np.searchsorted(fs, cam['source_frames'])
assert np.array_equal(fs[idx], cam['source_frames'])
K_ef = np.asarray(ef['hand_projection_K_full'])[idx]

def retarget(slot):
    j = np.asarray(ef['hand_joint_xyz_metric_full'])[idx, slot]
    valid = np.asarray(ef['hand_metric_valid_full'])[idx, slot] & np.asarray(ef['hand_projection_K_valid_full'])[idx]
    filled = np.asarray(ef['hand_missing_fill_full'])[idx, slot]
    clt = ef['joint_contact_logits'][idx, slot]
    if torch.is_tensor(clt) and clt.dtype == torch.bfloat16:
        clt = clt.float()
    confidence = np.asarray(clt)
    pix = j @ K_ef.transpose(0, 2, 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = (pix[..., :2] / pix[..., 2:] + .5) * np.array([ra_w / ef_w, ra_h / ef_h]) - .5
    R_cam = cam['w2c'][:, :3, :3]; t_cam = cam['w2c'][:, :3, 3]
    p = (np.concatenate((uv, np.ones_like(uv[..., :1])), axis=-1) @ np.linalg.inv(cam['intrinsic']).T) * j[..., 2:]
    world = (p - t_cam[:, None, :] / metric_scale) @ R_cam
    valid &= np.isfinite(world).all(axis=(1, 2)) & np.all(j[..., 2] > .05, axis=1)
    pad = np.full((len(valid), 4, 4), np.nan)
    grip = np.full(len(valid), np.nan)
    for k in np.flatnonzero(valid):
        try:
            xyz, rot, g = svd_gripper_pose(world[k, 0], world[k, 4], world[k, 8], 'right' if slot == 1 else 'left')
            pad[k] = np.eye(4); pad[k, :3, :3] = rot
            pad[k, :3, 3] = xyz + PAD_FWD * rot[:, 0]
            grip[k] = g
        except (ValueError, np.linalg.LinAlgError):
            valid[k] = False
    return dict(src=fs[idx].copy(), valid=valid, filled=filled, world=world, pad=pad, grip=grip, contact=confidence)

s0 = retarget(0)
s1 = retarget(1)

# object target (flask) from the frozen pair
pair = np.load(BASE / 'examples/r1_multicontact/runs/five-case-review/round13/ep4/pair/paired_targets.npz', allow_pickle=False)
psf = np.asarray(pair['src_frames'])
pobj = np.asarray(pair['T_world_object'])
ppad = np.asarray(pair['T_world_pad'])
print('pair frames', psf[0], psf[-1], 'object_id', pair['object_ids'][0])

def p2o(pad, obj, f):
    i = np.searchsorted(psf, f); i = np.clip(i, 0, len(psf)-1)
    return np.linalg.norm(pad[:3,3] - obj[i,:3,3]) * 1000

# per-slot: pad-to-flask distance over the run
for name, s in (('LEFT(0)', s0), ('RIGHT(1)', s1)):
    v = s['valid']
    n = int(v.sum())
    dist = np.array([p2o(s['pad'][k], pobj, s['src'][k]) for k in range(len(s['src'])) if v[k]])
    srcv = s['src'][v]
    dopen = np.array([s['grip'][k] for k in range(len(s['src'])) if v[k]])
    print('\n=== %s slot: valid=%d/%d frames ===' % (name, n, len(s['src'])))
    print('  pad-flask dist mm: p5=%.1f p50=%.1f p95=%.1f min=%.1f max=%.1f' % (
        np.percentile(dist,5), np.median(dist), np.percentile(dist,95), dist.min(), dist.max()))
    print('  frames with pad within 30mm of flask:', srcv[dist < 30].tolist()[:80], 'count=', int((dist < 30).sum()))
    print('  grip(jv) m: min=%.4f max=%.4f p50=%.4f' % (dopen.min(), dopen.max(), np.median(dopen)))
    # wrist world position z (height above bench)
    wz = s['world'][:, 0, 2] * 1000
    print('  wrist z mm: p5=%.0f p50=%.0f p95=%.0f' % (np.percentile(wz,5), np.median(wz), np.percentile(wz,95)))
    # contact logits at the 21 joints
    cl = np.array([s['contact'][k].max() for k in range(len(s['src'])) if v[k]])
    print('  contact_logits max per frame: p50=%.3f max=%.3f; frames with max>0.5:' % (np.median(cl), cl.max()))
    print('    ', srcv[cl > 0.5].tolist()[:80], 'count=', int((cl > 0.5).sum()))

# cross-check: which slot's pad is closer to flask at key frames
for f in (545, 555, 560, 580, 621, 777, 825):
    print('\nF%d:' % f)
    for name, s in (('LEFT(0)', s0), ('RIGHT(1)', s1)):
        k = np.searchsorted(s['src'], f)
        if k < len(s['src']) and s['src'][k] == f and s['valid'][k]:
            print('  %s pad-flask=%.1f mm' % (name, p2o(s['pad'][k], pobj, f)))
        else:
            print('  %s invalid at F%d' % (name, f))

# Save slot0 (left) for reference
np.savez_compressed('/tmp/ef3r_ep4/ep4_left_slot0.npz',
    source_frames=s0['src'], valid=s0['valid'], filled=s0['filled'],
    world_joints=s0['world'], T_world_pad_retarget=s0['pad'], grip_retarget=s0['grip'],
    contact_logits=s0['contact'])
print('\nsaved left slot0 -> /tmp/ef3r_ep4/ep4_left_slot0.npz')
