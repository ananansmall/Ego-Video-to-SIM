"""Left-hand (slot0) credibility for ep4 531..840.

Two independent checks:
  A) 2D: fingers j4/j8 mean vs SAM3 flask mask bbox center (normalized by diag).
  B) 3D: reprojected world joints; are they at a plausible hand depth relative
     to the observed flask surface AND distinct from slot1's hand?

Also compare slot0's world position vs the native large bottle (bottle_inst0)
to see if the left hand plausibly holds the OTHER bottle in the same scene.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

BASE = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
ROOT = BASE / 'examples/egoexplore/ep4/runs/source-small-flask-20261117'
sys.path.insert(0, str(BASE / 'examples/456483158-mobile-grasp/scene_agile'))

ef = torch.load('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt',
                map_location='cpu', weights_only=True, mmap=True)
cam = np.load(ROOT / 'camera/dense/camera_poses_ras.npz')
metric_scale = float(json.loads((ROOT / 'camera/support_depth_probe.json').read_text())['ras_per_ef3r_meter'])
ra_h, ra_w = cam['image_hw']; ef_h, ef_w = ef['root_intrinsics']['image_size_hw']
fs = np.asarray(ef['source_frame_indices'])
idx = np.searchsorted(fs, cam['source_frames'])
assert np.array_equal(fs[idx], cam['source_frames'])
K_ef = np.asarray(ef['hand_projection_K_full'])[idx]

def world_joints(slot):
    j = np.asarray(ef['hand_joint_xyz_metric_full'])[idx, slot]
    valid = np.asarray(ef['hand_metric_valid_full'])[idx, slot] & np.asarray(ef['hand_projection_K_valid_full'])[idx]
    filled = np.asarray(ef['hand_missing_fill_full'])[idx, slot]
    pix = j @ K_ef.transpose(0, 2, 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = (pix[..., :2] / pix[..., 2:] + .5) * np.array([ra_w/ef_w, ra_h/ef_h]) - .5
    R_cam = cam['w2c'][:, :3, :3]; t_cam = cam['w2c'][:, :3, 3]
    p = (np.concatenate((uv, np.ones_like(uv[..., :1])), axis=-1) @ np.linalg.inv(cam['intrinsic']).T) * j[..., 2:]
    world = (p - t_cam[:, None, :] / metric_scale) @ R_cam
    valid &= np.isfinite(world).all(axis=(1, 2)) & np.all(j[..., 2] > .05, axis=1)
    return world, uv, valid, filled

# SAM3 flask mask
m = np.load(ROOT / 'masks/sam3_tracker_point_track/small_flask_point_track.npz', allow_pickle=True)
mask_frame = m['source_frame']; bbox = m['bbox_xyxy']; obs = m['observed']
pair = np.load(BASE / 'examples/r1_multicontact/runs/five-case-review/round13/ep4/pair/paired_targets.npz', allow_pickle=False)
psf = np.asarray(pair['src_frames']); pobj = np.asarray(pair['T_world_object'])

def flask_center(sf):
    i = min(np.searchsorted(psf, sf), len(psf)-1)
    return pobj[i, :3, 3]

w0, uv0, v0, f0 = world_joints(0)
w1, uv1, v1, f1 = world_joints(1)
srcf = fs[idx]

print('=== 2D fingers vs flask mask bbox (slot0/left) ===')
wf = {int(f): k for k, f in enumerate(srcf)}
rows = []
for i, f in enumerate(mask_frame):
    j = wf.get(int(f))
    if j is None or not v0[j] or f0[j] or not obs[i]:
        continue
    b = bbox[i]
    diag = np.linalg.norm(b[2:]-b[:2])
    fingers = uv0[j, [4, 8]]
    delta = np.linalg.norm(fingers.mean(0) - (b[2:]+b[:2])/2) / diag
    rows.append((f, delta, float(diag)))
inside = [r for r in rows if r[1] < 0.5]
print('  frames fingers-on-flask-mask (delta<0.5):', [r[0] for r in inside][:90], 'count=', len(inside))

print('\n=== 3D left(slot0) wrist position vs flask ===')
df = np.array([np.linalg.norm(w0[k, 0] - flask_center(srcf[k]))*1000 for k in range(len(srcf)) if v0[k]])
srcv = srcf[v0]
print('  slot0 wrist-flask dist mm: p50=%.1f min=%.1f p95=%.1f' % (np.median(df), df.min(), np.percentile(df,95)))
print('  slot0 wrist z mm p50=%.0f p5=%.0f p95=%.0f' % (np.median(w0[v0,0,2])*1000, np.percentile(w0[v0,0,2],5)*1000, np.percentile(w0[v0,0,2],95)*1000))

print('\n=== slot0 vs slot1 hand separation (two distinct hands?) ===')
d01 = np.linalg.norm(w0[:, 0] - w1[:, 0], axis=1)
d01v = d01[v0 & v1] * 1000
print('  wrist wrist-dist L-R mm: p50=%.1f min=%.1f p95=%.1f' % (np.median(d01v), d01v.min(), np.percentile(d01v,95)))

print('\n=== focused frames: slot0 wrist world (m) & uv, slot1 for comparison ===')
for f in (560, 580, 600, 621, 699, 742, 777, 825):
    k = np.searchsorted(srcf, f)
    print('F%d:' % f)
    for nm, wj, uv, vv, ff in (('L0', w0, uv0, v0, f0), ('R1', w1, uv1, v1, f1)):
        if k < len(srcf) and srcf[k] == f and vv[k]:
            print('   %s wrist=%.3f,%.3f,%.3f uv=(%.0f,%.0f) fill=%s' % (
                nm, *wj[k, 0], *uv[k, 0], ff[k]))
        else:
            print('   %s invalid' % nm)
