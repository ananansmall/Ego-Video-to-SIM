"""Grasp-anchor analysis: which hand slot actually surrounds the small flask neck.

Measures per slot: grasp anchor = midpoint of MANO thumb tip j4 / index tip j8
(camera->RAS world via same public adapter), distance to flask object center,
and finger span |j4-j8| vs measured flask neck span 31.8mm.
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
ra_h, ra_w = cam['image_hw']
ef_h, ef_w = ef['root_intrinsics']['image_size_hw']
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
        uv = (pix[..., :2] / pix[..., 2:] + .5) * np.array([ra_w / ef_w, ra_h / ef_h]) - .5
    R_cam = cam['w2c'][:, :3, :3]; t_cam = cam['w2c'][:, :3, 3]
    p = (np.concatenate((uv, np.ones_like(uv[..., :1])), axis=-1) @ np.linalg.inv(cam['intrinsic']).T) * j[..., 2:]
    world = (p - t_cam[:, None, :] / metric_scale) @ R_cam
    valid &= np.isfinite(world).all(axis=(1, 2)) & np.all(j[..., 2] > .05, axis=1)
    return world, valid, filled

pair = np.load(BASE / 'examples/r1_multicontact/runs/five-case-review/round13/ep4/pair/paired_targets.npz', allow_pickle=False)
psf = np.asarray(pair['src_frames'])
pobj = np.asarray(pair['T_world_object'])
flask_neck = 0.0318  # measured_neck_span_m from source_pair_manifest

def flask_at(sf):
    i = np.searchsorted(psf, sf); i = np.clip(i, 0, len(psf)-1)
    return pobj[i, :3, 3]

for (name, slot) in (('LEFT(0)', 0), ('RIGHT(1)', 1)):
    wj, valid, filled = world_joints(slot)
    src = fs[idx]
    # grasp anchor = midpoint j4/j8 ; finger span = |j4-j8|
    anchor = (wj[:, 4] + wj[:, 8]) / 2
    span = np.linalg.norm(wj[:, 8] - wj[:, 4], axis=1)
    v = valid
    # distance from grasp anchor to flask
    d = np.zeros(len(src))
    for k in range(len(src)):
        d[k] = np.linalg.norm(anchor[k] - flask_at(src[k]))
    dv = d[v] * 1000
    print('\n=== %s slot: valid=%d ===' % (name, int(v.sum())))
    print('  anchor-flask dist mm: p5=%.1f p50=%.1f p95=%.1f min=%.1f max=%.1f' % (
        np.percentile(dv,5), np.median(dv), np.percentile(dv,95), dv.min(), dv.max()))
    print('  frames anchor<50mm to flask:', src[v & (d<0.050)].tolist()[:90], 'count=', int((v & (d<0.050)).sum()))
    print('  frames anchor<80mm to flask:', src[v & (d<0.080)].tolist()[:90], 'count=', int((v & (d<0.080)).sum()))
    sp = span[v] * 1000
    print('  finger span mm: p5=%.1f p50=%.1f p95=%.1f min=%.1f max=%.1f (flask neck=31.8)' % (
        np.percentile(sp,5), np.median(sp), np.percentile(sp,95), sp.min(), sp.max()))
    print('  frames span in [25,45]mm near flask:', src[v & (d<0.080) & (span>0.024) & (span<0.046)].tolist()[:90],
          'count=', int((v & (d<0.080) & (span>0.024) & (span<0.046)).sum()))
    # at grasp window F560-621
    gw = (src>=560)&(src<=621)&v
    if gw.any():
        print('  during grasp window F560-621: anchor-flask p50=%.1f min=%.1f ; span p50=%.1f' % (
            np.median(d[gw]*1000), d[gw].min()*1000, np.median(span[gw]*1000)))

# focused frame listing
for f in (545, 555, 560, 580, 600, 621, 699, 777, 825):
    print('\nF%d:' % f)
    for name, slot in (('L', 0), ('R', 1)):
        wj, valid, filled = world_joints(slot)
        src = fs[idx]
        k = np.searchsorted(src, f)
        if k < len(src) and src[k] == f and valid[k]:
            anchor = (wj[k,4]+wj[k,8])/2
            span = np.linalg.norm(wj[k,8]-wj[k,4])
            df = np.linalg.norm(anchor - flask_at(f))*1000
            z = wj[k,0,2]*1000
            print('  %s: anchor-flask=%.1f mm span=%.1f mm wrist_z=%.0f mm fill=%s' % (
                name, df, span*1000, z, filled[k]))
        else:
            print('  %s: invalid' % name)
