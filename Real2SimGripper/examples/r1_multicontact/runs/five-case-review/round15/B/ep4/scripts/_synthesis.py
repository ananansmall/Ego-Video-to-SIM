"""Final hand-side synthesis for ep4.

Combines:
  1) pair's own grasp windows (agile manifest): grasp_lift+place_release F560-840,
     pick from source_pair_manifest pick_source_anchor F545, release F825.
  2) slot1 (right) pick-pool mask-inside frames vs slot0.
  3) slot1 fingers-on-mask during the grasp + release windows only (credible).
  4) socket where each slot's fingers are inside mask during windows.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

BASE = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
ROOT = BASE / 'examples/egoexplore/ep4/runs/source-small-flask-20261117'
ef = torch.load('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt',
                map_location='cpu', weights_only=True, mmap=True)
cam = np.load(ROOT / 'camera/dense/camera_poses_ras.npz')
ra_h, ra_w = cam['image_hw']; ef_h, ef_w = ef['root_intrinsics']['image_size_hw']
fs = np.asarray(ef['source_frame_indices'])
idx = np.searchsorted(fs, cam['source_frames'])
assert np.array_equal(fs[idx], cam['source_frames'])
K_ef = np.asarray(ef['hand_projection_K_full'])[idx]
mf = np.asarray(ef['hand_missing_fill_full'])
m = np.load(ROOT / 'masks/sam3_tracker_point_track/small_flask_point_track.npz', allow_pickle=True)
mask_frame = m['source_frame']; bbox = m['bbox_xyxy']; obs = m['observed']
wf = {int(f): k for k, f in enumerate(fs[idx])}

def mask_inside(slot):
    uvout = []
    for i, f in enumerate(mask_frame):
        j = wf.get(int(f))
        if j is None:
            uvout.append(None); continue
        pix = np.asarray(ef['hand_joint_xyz_metric_full'])[idx][j, slot] @ K_ef[j].T
        uv = (pix[..., :2] / pix[..., 2:] + .5) * np.array([ra_w/ef_w, ra_h/ef_h]) - .5
        b = bbox[i]
        diag = np.linalg.norm(b[2:]-b[:2])
        delta = np.linalg.norm(uv[[4, 8]].mean(0) - (b[2:]+b[:2])/2) / diag
        uvout.append((int(f), delta, bool(obs[i])))
    return uvout

GRASP = (560, 840)  # registered window
for slot, name in ((1, 'RIGHT(1) used-as-right'), (0, 'LEFT(0)')):
    rows = mask_inside(slot)
    inside_grasp = [r[0] for r in rows if r is not None and r[1] is not None and r[1] < 0.5 and GRASP[0] <= r[0] <= GRASP[1]]
    inside_all = [r[0] for r in rows if r is not None and r[1] is not None and r[1] < 0.5]
    print('%s: fingers-inside-small-flask-mask in registered window F560-840: %d frames' % (name, len(inside_grasp)))
    print('   frames:', inside_grasp[:120])
    print('   outside-window inside frames:', [f for f in inside_all if not (GRASP[0]<=f<=GRASP[1])])
    rel = [f for f in inside_grasp if f >= 800]
    print('   in release region (>=800):', rel[:60])

print('\nmanifests: pick_source_anchor=545, grasp window 560-840, release F825, release_anchor_iou=0.844')
