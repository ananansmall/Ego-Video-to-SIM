import json
from pathlib import Path

import numpy as np
import torch

source = Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4')
ef_path = Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt')
ras = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954-stage3-recovery/ras')
out = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/source_evidence')

p = torch.load(ef_path, map_location='cpu', weights_only=True)
assert Path(p['video_path']).resolve() == source.resolve()
source_frames = np.asarray(p['source_frame_indices'], dtype=int)
assert np.array_equal(source_frames, np.arange(3109))
valid = np.asarray(p['hand_metric_valid_full'], dtype=bool)
camera_valid = np.asarray(p['camera_pose_metric_valid_full'], dtype=bool)
contacts = {k: (p[k].detach().float().cpu().numpy() if hasattr(p[k], 'detach') else np.asarray(p[k])) for k in ('joint_contact_logits', 'vertex_contact_logits') if k in p}
video_info = json.loads((out / 'video_info.json').read_text())
assert video_info['frame_count'] == len(source_frames)
coord = json.loads((ras / 'coordinate_alignment.json').read_text())
samples = np.linspace(0, coord['total_frames'] - 1, coord['n_frames']).astype(int)
pickplace = json.loads((ras / 'pick_place_frames.json').read_text())['interactions']

def contact_stats(array, first, last):
    x = np.asarray(array[first:last + 1], dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {'finite': 0}
    return {'finite': int(len(x)), 'min': float(x.min()), 'median': float(np.median(x)), 'p95': float(np.quantile(x, .95)), 'max': float(x.max())}

events = []
for event in pickplace:
    if event['instance_name'] != 'bottle_inst0':
        continue
    first = int(event['pick_frame'])
    last = int(event['place_frame'])
    i0 = int(np.argmin(np.abs(samples - first)))
    i1 = int(np.argmin(np.abs(samples - last)))
    exact_first, exact_last = int(samples[i0]), int(samples[i1])
    events.append({
        'instance': event['instance_name'], 'ras_pick_frame_approx': first, 'ras_place_frame_approx': last,
        'nearest_exact_ras_sample_indices': [i0, i1], 'nearest_exact_source_frames': [exact_first, exact_last],
        'nearest_sample_pick_error_frames': exact_first - first, 'nearest_sample_place_error_frames': exact_last - last,
        'ef3r_camera_valid_count_exact_interval': int(camera_valid[exact_first:exact_last + 1].sum()),
        'ef3r_hand_valid_counts_exact_interval_by_slot': valid[exact_first:exact_last + 1].sum(axis=0).astype(int).tolist(),
        'ef3r_hand_valid_fraction_by_slot': valid[exact_first:exact_last + 1].mean(axis=0).tolist(),
        'contact_logits': {k: {'shape': list(v.shape[1:]), 'interval': contact_stats(v, exact_first, exact_last)} for k, v in contacts.items()},
    })

report = {
    'source': str(source), 'ef3r_cache': str(ef_path), 'source_fps': video_info['fps'],
    'source_frame_count': len(source_frames), 'camera_valid_count': int(camera_valid.sum()),
    'hand_valid_count_by_slot': valid.sum(axis=0).astype(int).tolist(),
    'hand_valid_fraction_by_slot': valid.mean(axis=0).tolist(),
    'sampled_ras_source_frames': samples.tolist(), 'ras_frame_ratio_for_detector_only': pickplace[0].get('frame_ratio'),
    'bottle_inst0_ras_interactions': events,
    'slot_semantics_unverified': True,
    'contact_logits_are_model_outputs_not_physical_contact': True,
    'ef3r_index_domain_contract': p.get('index_domain_contract'),
    'ef3r_clip_metadata': p.get('clip_metadata'),
}
(out / 'ef3r_event_evidence.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))

