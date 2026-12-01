import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np

ROOT = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT = ROOT / 'examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab'
SRC = ROOT / 'examples/chairbottle/runs/exit-route-c/package'
assert OUT.is_dir()
assert not any((OUT / name).exists() for name in ('A', 'B', 'manifest.json'))
sys.path.insert(0, str(ROOT / 'examples/chairbottle'))
import build_exit_route as route

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

with np.load(SRC / 'paired_targets.npz', allow_pickle=False) as z:
    arrays = {k: z[k] for k in z.files}
base = arrays['base_reference_se2'].copy()
mesh_dir = SRC / 'scene_assets'
# Select the largest preflighted clearance margin that leaves the same fixed
# start/goal stations valid. 60 mm and above reject those stations; 40 mm is
# therefore the deterministic maximum for this frozen task window.
margin = 0.04
waypoints, length = route.corridor_lane(mesh_dir, margin)
lane = route.resample_lane(waypoints, route.LANE_LAST-route.LANE_FIRST+1,
                           base[route.LANE_FIRST, 2], base[route.LANE_LAST, 2])
base_b = base.copy()
base_b[route.LANE_FIRST:route.LANE_LAST+1] = lane
arrays_b = dict(arrays)
arrays_b['base_reference_se2'] = base_b

for name, payload in [('A', arrays), ('B', arrays_b)]:
    p = OUT / name / 'package'
    p.parent.mkdir(parents=True, exist_ok=False)
    shutil.copytree(SRC, p)
    np.savez_compressed(p / 'paired_targets.npz', **payload)

# Verify the pair: only the base reference can differ.
changed = []
for key in arrays:
    if not np.array_equal(arrays[key], arrays_b[key]):
        changed.append(key)
assert changed == ['base_reference_se2'], changed
assert np.array_equal(arrays['T_world_pad'], arrays_b['T_world_pad'])
assert np.array_equal(arrays['T_world_object'], arrays_b['T_world_object'])
assert np.array_equal(arrays['T_pad_object'], arrays_b['T_pad_object'])
manifest = {
    'experiment': 'EAR-inspired local spatial A/B; not Pixel-UMI reproduction',
    'sample': 'Chairbottle exit-route C, 592 source frames; frozen package targets and scene assets',
    'source_package': str(SRC),
    'source_pair_sha256': sha(SRC / 'paired_targets.npz'),
    'scene_mesh_sha256': {n: sha(mesh_dir / f'{n}.obj') for n in ('chair','desk','table')},
    'A': 'existing clearance-aware 2 cm base-hull A* route C, copied unchanged',
    'B': 'same A* and same collision hull, 4 cm mesh buffer (largest fixed-station-feasible margin; >=6 cm preflight rejects station)',
    'route_window_package_indices': [route.LANE_FIRST, route.LANE_LAST],
    'route_window_source_frames': [int(arrays['src_frames'][route.LANE_FIRST]), int(arrays['src_frames'][route.LANE_LAST])],
    'corridor_waypoints_B': len(waypoints),
    'corridor_length_m_B': float(length),
    'changed_arrays': changed,
    'frames': int(len(arrays['src_frames'])),
    'source_frames_first_last': [int(arrays['src_frames'][0]), int(arrays['src_frames'][-1])],
    'base_reference_max_abs_change_xyz_yaw': np.max(np.abs(base_b-base), axis=0).tolist(),
    'frozen_targets_exact': ['T_world_pad','T_world_object','T_pad_object','grip','grip_states','src_frames'],
}
(OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(manifest, indent=2))
