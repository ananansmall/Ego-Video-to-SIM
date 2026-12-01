"""Hand-side verification for ep4: which EF3R slot holds the flask.

The pair construction (build_source_pair.py) picks the frame whose fingers
(mask-space delta of uv j4/j8 vs mask bbox center) best aligns fingers to the
SAM3 flask mask. We reproduce that pick-criterion for both slots to see which
slot is 'fingers on flask', independent of the side=1 label.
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

# --- load the SAM3 flask mask track (same as build_source_pair) ---
m = np.load(ROOT / 'masks/sam3_tracker_point_track/small_flask_point_track.npz', allow_pickle=True)
mask_frame = m['source_frame']
bbox = m['bbox_xyxy']
obs = m['observed']

def uv_hand(slot):
    j = np.asarray(ef['hand_joint_xyz_metric_full'])[idx, slot]
    valid = np.asarray(ef['hand_metric_valid_full'])[idx, slot] & np.asarray(ef['hand_projection_K_valid_full'])[idx]
    filled = np.asarray(ef['hand_missing_fill_full'])[idx, slot]
    pix = j @ K_ef.transpose(0, 2, 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = (pix[..., :2] / pix[..., 2:] + .5) * np.array([ra_w / ef_w, ra_h / ef_h]) - .5
    return uv, valid, filled

print('mask track source frames:', mask_frame[0], mask_frame[-1], 'n', len(mask_frame))
print('obs (observed) count:', int(obs.sum()))
for (name, slot) in (('LEFT(0)', 0), ('RIGHT(1)', 1)):
    uv, valid, filled = uv_hand(slot)
    w_i = {int(f): k for k, f in enumerate(fs[idx])}
    # reproduce pick_pool: for each frame where hand valid & not filled & obs and <=0.9s:
    rows = []
    for i, f in enumerate(mask_frame):
        j = w_i.get(int(f))
        if j is None or not valid[j] or filled[j] or not obs[i]:
            continue
        b = bbox[i]
        diag = np.linalg.norm(b[2:] - b[:2])
        fingers = uv[j, [4, 8]]
        delta = np.linalg.norm(fingers.mean(0) - (b[2:] + b[:2]) / 2) / diag
        q = np.asarray(ef['hand_joint_xyz_metric_full'])[idx][j, slot]
        pinch = np.linalg.norm(q[4] - q[8])
        rows.append((delta + 3 * pinch, int(f), float(delta), float(pinch)))
    if not rows:
        print('  %s: no matching rows' % name); continue
    rows_sorted = sorted(rows)
    best = rows_sorted[0]
    print('\n=== %s slot pick-pool: %d rows ===' % (name, len(rows)))
    print('  best (min delta+3pinch): F=%d delta=%.3f pinch=%.3f mm' % (best[1], best[2], best[3]*1000))
    below = [r for r in rows_sorted if r[2] < 0.5]
    print('  frames with mask-delta<0.5:', [r[1] for r in below][:80], 'count=', len(below))
    # all frames where fingers' midpoint inside mask bbox (delta<0.5 diag)
    inside = [r[1] for r in rows if r[2] < 0.5]
    print('  count fingers-inside-flask-mask:', len(inside))
