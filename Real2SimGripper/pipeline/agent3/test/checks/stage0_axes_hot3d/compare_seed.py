import argparse
import csv
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description='Compare full Stage 0 runs for an initial-left-guess-only diagnostic')
ap.add_argument('baseline', type=Path)
ap.add_argument('seeded', type=Path)
ap.add_argument('out', type=Path)
a = ap.parse_args()

def load(path):
    with (path/'stage0_0_frame_errors.csv').open() as f:
        rows = list(csv.DictReader(f))
    np.testing.assert_array_equal([int(row['source_frame']) for row in rows],range(150))
    read = lambda key: np.array([float(row[key]) for row in rows])
    lmask = np.array([row['left_hand_observed']=='True' for row in rows])
    rmask = np.array([row['hand_observed']=='True' for row in rows])
    np.testing.assert_array_equal(lmask,np.arange(150)>=12)
    assert rmask.all()
    commands = dict(np.load(path/'commands.npz'))
    identities = json.loads((path/'stage0_0_render_metrics.json').read_text())
    return read, lmask, rmask, commands, identities

b = load(a.baseline)
c = load(a.seeded)
for key in ('trace_sha256','package_sha256','video_sha256','base_input_convention','frames_rendered'):
    assert b[4].get(key)==c[4].get(key),(key,b[4].get(key),c[4].get(key))
for key in ('solver_limits','actual_limits','joint_names','selected','q_neutral','weights','joint_step_max'):
    np.testing.assert_array_equal(b[3][key],c[3][key])
np.testing.assert_array_equal(b[3]['seed'][:-6],c[3]['seed'][:-6])
assert not np.array_equal(b[3]['seed'][-6:],c[3]['seed'][-6:])
np.testing.assert_array_equal(b[1],c[1])
np.testing.assert_array_equal(b[2],c[2])
out={}
for name, (read,lmask,rmask,cmd,_) in [('public',b),('seed_only',c)]:
    tree={}
    for split, mask in [('full',np.ones(150,bool)),('selection',np.arange(150)<120),('holdout',np.arange(150)>=120)]:
        tree[split]={}
        for side, joint_mask, pos, ori in [('left',lmask,'left_target_to_fk_mm','left_target_to_fk_deg'),
                                            ('right',rmask,'pad_position_error_mm','pad_orientation_error_deg')]:
            elig=mask & joint_mask
            tree[split][side]=dict(n=int(elig.sum()),pos_p95_mm=float(np.percentile(read(pos)[elig],95)),
                                   orientation_p95_deg=float(np.percentile(read(ori)[elig],95)))
    for i in (12,110):
        tree[f'F{i:03}']=dict(left_pos_mm=float(read('left_target_to_fk_mm')[i]),
                              left_ori_deg=float(read('left_target_to_fk_deg')[i]))
    tree['min_body_proxy_clearance_mm']=float(read('body_proxy_clearance_mm').min())
    tree['max_joint_step_deg']=float(read('joint_step_deg').max())
    tree['min_solver_margin_deg']=float(np.degrees(np.min(np.minimum(
        cmd['arm']-cmd['solver_limits'][:,0],cmd['solver_limits'][:,1]-cmd['arm']))))
    out[name]=tree
out['largest_left_joint_delta_deg']=dict(seed=float(np.max(np.abs(np.degrees(b[3]['seed'][-6:]-c[3]['seed'][-6:])))),
    **{f'F{i:03}':float(np.max(np.abs(np.degrees(b[3]['arm'][i,-6:]-c[3]['arm'][i,-6:])))) for i in (0,11,12,110)})
a.out.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
