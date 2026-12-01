import json
import sys
from pathlib import Path

import numpy as np
import torch

repo = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
sys.path.insert(0, str(repo / 'examples/egoexplore/video_to_r1'))
from register_video_observations import fit_registration

run = repo / 'examples/egoexplore/ep4/runs/ras-native-r1-20261117'
ras = repo / 'examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954-stage3-recovery/ras'
video = Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4')
ef_path = Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt')
p = torch.load(ef_path, map_location='cpu', weights_only=True)
ef_frames = np.asarray(p['source_frame_indices'], dtype=int)
ef_w2c = np.asarray(p['camera_pose_metric_full'], dtype=float)
ef_valid = np.asarray(p['camera_pose_metric_valid_full'], dtype=bool)
with np.load(run / 'ras_cameras.npz', allow_pickle=False) as d:
    ras_frames = np.asarray(d['source_frames'], dtype=int)
    ras_w2c = np.asarray(d['w2c'], dtype=float)[:, :3, :4].copy()
a = json.loads((ras / 'coordinate_alignment.json').read_text())
R, t = np.asarray(a['R']), np.asarray(a['t'])
ras_w2c[:, :3, :3] = ras_w2c[:, :3, :3] @ R.T
ras_w2c[:, :3, 3] -= ras_w2c[:, :3, :3] @ t
frames, ei, ri = np.intersect1d(ef_frames, ras_frames, return_indices=True)
valid = ef_valid[ei] & np.isfinite(ef_w2c[ei]).all(axis=(1, 2)) & np.isfinite(ras_w2c[ri]).all(axis=(1, 2))
frames, ei, ri = frames[valid], ei[valid], ri[valid]
windows = {'bottle0_first':[466,1398], 'bottle0_second':[1476,1787], 'bottle0_third':[2331,2874]}
results = []
for name, (lo, hi) in windows.items():
    ids = np.flatnonzero((frames >= lo) & (frames <= hi))
    local_frames = frames[ids]
    split = np.arange(len(ids)) % 3 == 0
    train = np.flatnonzero(~split)
    rot, scale, shift, errors, angles = fit_registration(ef_w2c[ei[ids]], ras_w2c[ri[ids]], train)
    err_mm = 1000 * errors / scale
    results.append({'window':name, 'lo_hi':[lo,hi], 'n_cameras':len(ids), 'frames':local_frames.tolist(),
                    'train_frames':local_frames[~split].tolist(), 'heldout_frames':local_frames[split].tolist(),
                    'scale_ef_m_to_ras':float(scale), 'heldout_p95_mm':float(np.quantile(err_mm[split],.95)),
                    'heldout_median_mm':float(np.median(err_mm[split])), 'heldout_p95_deg':float(np.quantile(angles[split],.95)),
                    'heldout_median_deg':float(np.median(angles[split])), 'heldout_err_mm':err_mm[split].tolist(),
                    'heldout_err_deg':angles[split].tolist(), 'R_ef_to_ras':rot.as_matrix().tolist(), 't_ef_to_ras':shift.tolist()})
report={'video':str(video), 'ef3r':str(ef_path), 'ras_alignment':str(ras/'coordinate_alignment.json'), 'results':results}
(run/'registration_window.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(results,indent=2))
