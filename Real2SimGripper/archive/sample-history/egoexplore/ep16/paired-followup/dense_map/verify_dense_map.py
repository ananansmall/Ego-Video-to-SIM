#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
base=Path(__file__).parent
repo=base.parents[4]
plan=json.loads((base/'plan.json').read_text())
diag=json.loads((base/'dense_map_diagnostics.json').read_text())
with np.load(repo/'examples/egoexplore/ep16/full_video/ras/ras_map/ras_raw.npz') as z: old={k:z[k] for k in z.files}
with np.load(base/'ras_dense_raw.npz') as z: dense={k:z[k] for k in z.files}
with np.load(base/'ras_dense_merged.npz') as z: merged={k:z[k] for k in z.files}
train=list(map(int,plan['preserved_anchor_frames']))
added=list(map(int,plan['ef3r_depth_exact_frames']))
mi={int(f):i for i,f in enumerate(merged['source_frames'])}
oi={int(f):i for i,f in enumerate(old['source_frames'])}
assert len(dense['source_frames'])==49
assert set(added).issubset(set(map(int,dense['source_frames'])))
assert len(set(train)&set(plan['heldout_frames_preserved_without_fit']))==0
for f in train:
 for key in ('w2c','points','rgb','confidence','depth'):
  assert np.array_equal(merged[key][mi[f]],old[key][oi[f]]), (f,key)
assert set(train+added)==set(map(int,merged['source_frames']))
assert np.isfinite(diag['similarity_new_to_original_map']['scale'])
assert diag['similarity_new_to_original_map']['train_camera_center_rmse_map_units']<0.05
assert len(diag['object_depth_scaling']['rows'])>=20
assert len(diag['localization_comparison']['dense'])==2
print(json.dumps({'ok':True,'dense_frames':len(dense['source_frames']),'preserved_original_rows':len(train),
 'added_metric_depth_rows':len(added),'merged_frames':len(merged['source_frames']),
 'train_center_rmse_map_units':diag['similarity_new_to_original_map']['train_camera_center_rmse_map_units'],
 'object_depth_diagnostic_frames':len(diag['object_depth_scaling']['rows'])},indent=2))
