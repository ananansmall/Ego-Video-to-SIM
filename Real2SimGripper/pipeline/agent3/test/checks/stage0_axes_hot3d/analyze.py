import argparse
import csv
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser(description='HOT3D same-frame source, retarget, actual-Q FK and bounded independent IK')
for name in ('repo','package','trace','landmarks','baseline','prior_csv','out'):
    ap.add_argument(name, type=Path)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
s = runpy.run_path(str(a.repo / 'pipeline/agent3/stage0/stage0_render.py'))
scene, robot = s['_build_scene']()
bp, rg = s['bp'], s['rg']
t = dict(np.load(a.trace))
g = dict(np.load(a.landmarks))
d = dict(np.load(a.baseline / 'commands.npz'))
pair = dict(np.load(a.package / 'paired_targets.npz'))
fixture = np.load(a.package / 'retarget_debug.npz')['fixture']
manifest = json.loads((a.package / 'agile_pair_manifest.json').read_text())
hash_file = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert hash_file(a.trace) == manifest['stage0_sha256']
assert hash_file(a.landmarks) == manifest['source_landmarks_sha256']
assert hash_file(a.package / 'paired_targets.npz') == manifest['pair_sha256']
frames = t['src_frames']
np.testing.assert_array_equal(frames, np.arange(150))
np.testing.assert_array_equal(frames, g['src_frames'])
np.testing.assert_array_equal(frames, pair['src_frames'])
with a.prior_csv.open() as f:
    prior = list(csv.DictReader(f))
np.testing.assert_array_equal(frames, [int(row['source_frame']) for row in prior])

def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1, 1)))

def geodesic(m):
    return np.degrees(np.arccos(np.clip((np.trace(m, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))

def stats(v):
    x = np.asarray(v)
    good = np.isfinite(x)
    return dict(n=int(good.sum()), median=float(np.median(x[good])), p95=float(np.percentile(x[good], 95)),
                max=float(np.max(x[good]))) if good.any() else dict(n=0)

def phase(i):
    return 'Approach' if i < onset else 'Carry' if i < place else 'Place' if i < release else 'Withdraw'

def pose(pos, rot):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, pos
    return m

geometry = json.loads((a.package / 'geometry.json').read_text())
timing = geometry['provenance']['grasp_release_evidence']
onset, place, release = map(timing.get, ['grasp_onset_frame', 'place_start_frame', 'release_onset_frame'])
arms, torso, _, left = s['build_joint_indices'](robot)
selected = list(d['selected'])
all_names = d['joint_names'].tolist()
assert selected == arms + torso + left
left_limits = d['actual_limits'][-6:]
assert np.allclose(d['solver_limits'][-6:], left_limits, atol=5e-6)
assert np.all(d['solver_limits'][:,0] >= d['actual_limits'][:,0]-5e-6)
assert np.all(d['solver_limits'][:,1] <= d['actual_limits'][:,1]+5e-6)
posw, oriw = d['weights']
step = np.radians(float(d['joint_step_max']))
seed_left, neutral_left = d['seed'][-6:], d['q_neutral'][-6:]
rng = np.random.default_rng(2078)
extra_seeds = rng.uniform(left_limits[:,0], left_limits[:,1], size=(6,6))
axis_names = ['entry', 'closure', 'normal']
rotations = {'identity': np.eye(3)}
rotations.update({f'{name}_{sgn:+d}': Rotation.from_rotvec(np.eye(3)[axis] * np.radians(sgn)).as_matrix()
                  for axis, name in enumerate(axis_names) for sgn in (-90, 90)})
assert np.isclose(geodesic(rotations['entry_+90']), 90)
data = {}
for side, suffix, sign in [('right','',1), ('left','_left',-1)]:
    j = g['J_'+side] @ fixture[:3,:3].T + fixture[:3,3]
    mid = (j[:,0] + j[:,1]) / 2
    raw_x = unit(mid - j[:,5])
    raw_y = sign * unit(j[:,1] - j[:,0])
    raw_z = unit(np.cross(raw_x, raw_y))
    clean_x = unit(np.cross(raw_y, raw_z))
    source = np.tile(np.eye(4), (len(frames), 1, 1))
    source[:,:3,3] = mid
    source[:,:3,:3] = np.stack([clean_x,raw_y,raw_z], axis=-1)
    target = t['T_world_pad'+suffix]
    valid = t['hand_observed'+suffix]
    np.testing.assert_array_equal(valid, g['visible_'+side])
    raw = np.stack([raw_x,raw_y,raw_z], axis=-1)
    data[side] = dict(source=source, raw=raw, target=target, valid=valid,
                      fk=np.full_like(source,np.nan), mech=np.full((len(frames),3), np.nan))
independent = {mode: np.full_like(data['left']['fk'], np.nan) for mode in ('bounded','mechanical')}
independent_q = {mode: np.full((len(frames),6), np.nan) for mode in independent}

def get_fk(side, sel, q):
    return pose(*bp._gripper_pad_fk(robot, side, sel, q))

def score(pose1, target):
    return np.linalg.norm(np.r_[posw*(pose1[:3,3]-target[:3,3]), (oriw*(pose1[:3,:3]-target[:3,:3])).ravel()])

def refine(seed, lo, hi, target):
    seed = np.clip(seed,lo,hi)
    return bp.limit_aware_resolve(robot, 'left', left, seed, lo, hi, w_pos=posw, w_ori=oriw,
                                  target=(target[:3,3], target[:3,:3]), seed=seed)

prev_bounded = None
prev_mechanical = neutral_left
grips = d['q'][0].copy()
commands = d['q'].copy()
for i in frames:
    root = s['base_pose'](*d['base'][i])
    robot.set_root_pose(root)
    q = commands[i]
    for side, suffix in [('right',''),('left','_left')]:
        indices = [all_names.index(f'{side}_gripper_finger_joint{k}') for k in [1,2]]
        if data[side]['valid'][i]:
            grips[indices] = t['grip'+suffix][i]
        q[indices] = grips[indices]
    robot.set_qpos(q)
    for side, sel in [('right',arms + torso),('left',left)]:
        fk = get_fk(side, sel, q[sel])
        data[side]['fk'][i] = fk
        # Signed +Y on both link frames: left finger numbering is mirrored.
        points = [robot.find_link_by_name(f'{side}_gripper_finger_link{k}').get_entity_pose().p for k in [1,2]]
        data[side]['mech'][i] = unit((points[1]-points[0]) * (1 if side=='right' else -1))
        if data[side]['valid'][i]:
            tgt = data[side]['target'][i]
            pe = np.linalg.norm(fk[:3,3]-tgt[:3,3]) * 1e3
            oe = geodesic(tgt[:3,:3].T @ fk[:3,:3])
            pkey, okey = ('pad_position_error_mm','pad_orientation_error_deg') if side=='right' else ('left_target_to_fk_mm','left_target_to_fk_deg')
            assert abs(pe-float(prior[i][pkey])) < .01, (side,i,pe,prior[i][pkey])
            assert abs(oe-float(prior[i][okey])) < .02, (side,i,oe,prior[i][okey])
    tgt = data['left']['target'][i]
    if not data['left']['valid'][i]:
        if prev_bounded is not None:
            independent_q['bounded'][i] = prev_bounded
        continue
    lo, hi = left_limits.T
    starts = [q[left], prev_mechanical, seed_left, neutral_left, *extra_seeds]
    if prev_bounded is not None:
        starts.append(prev_bounded)
    candidates = [refine(start,lo,hi,tgt) for start in starts]
    scored = [(score(get_fk('left', left, candidate),tgt), candidate) for candidate in candidates]
    prev_mechanical = min(scored,key=lambda x:x[0])[1]
    independent_q['mechanical'][i] = prev_mechanical
    independent['mechanical'][i] = get_fk('left',left, prev_mechanical)
    if prev_bounded is not None:
        lo, hi = np.maximum(lo, prev_bounded-step), np.minimum(hi, prev_bounded+step)
    bounded = [refine(start,lo,hi,tgt) for start in [q[left], prev_mechanical, neutral_left if prev_bounded is None else prev_bounded]]
    scored = [(score(get_fk('left',left, candidate),tgt), candidate) for candidate in bounded]
    prev_bounded = min(scored,key=lambda x:x[0])[1]
    independent_q['bounded'][i] = prev_bounded
    independent['bounded'][i] = get_fk('left',left,prev_bounded)

margins = np.degrees(np.minimum(d['arm']-d['actual_limits'][:,0],d['actual_limits'][:,1]-d['arm']))
solver_margin = np.degrees(np.minimum(d['arm']-d['solver_limits'][:,0],d['solver_limits'][:,1]-d['arm']))
summary = dict(frames=len(frames), phase_boundaries=dict(grasp_onset=onset, place_start=place, release_onset=release),
               input_sha256={name:hash_file(path) for name,path in {
                   'weighted_svd_trace':a.trace,'official_landmarks':a.landmarks,
                   'frozen_pair':a.package/'paired_targets.npz','baseline_joint_commands':a.baseline/'commands.npz',
                   'reference_baseline_csv':a.prior_csv}.items()},
               joint_limits={all_names[j]:dict(URDF=d['actual_limits'][k].tolist(), IK=d['solver_limits'][k].tolist())
                             for k,j in enumerate(selected)}, split=dict(selection=[0,119], same_clip_holdout=[120,149]))
first_left = int(np.flatnonzero(data['left']['valid'])[0])
if first_left:
    robot.set_root_pose(s['base_pose'](*d['base'][first_left]))
    robot.set_qpos(commands[first_left])
    previous_q = commands[first_left-1,left]
    target = data['left']['target'][first_left]
    left_lo, left_hi = left_limits.T
    cold_lo = np.maximum(left_lo, previous_q-step)
    cold_hi = np.minimum(left_hi, previous_q+step)
    no_prep = refine(previous_q, cold_lo, cold_hi, target)
    cold_fk = get_fk('left',left,no_prep)
    parking_q = commands[0,left]
    acquired_q = independent_q['bounded'][first_left]
    prep_deg = float(np.degrees(np.max(np.abs(acquired_q-parking_q))))
    summary['first_observed_left_acquisition_probe'] = dict(
        frame=first_left, previous_left_observations=0,
        matched_limit_left_only_from_previous_public_q_pos_mm=float(np.linalg.norm(cold_fk[:3,3]-target[:3,3])*1e3),
        matched_limit_left_only_from_previous_public_q_ori_deg=float(geodesic(target[:3,:3].T@cold_fk[:3,:3])),
        unconstrained_initial_left_ik_ori_deg=float(geodesic(target[:3,:3].T@independent['bounded'][first_left,:3,:3])),
        max_joint_delta_from_park_to_oracle_entry_deg=prep_deg,
        min_number_of_10_deg_intervals=int(np.ceil(prep_deg/np.degrees(step))),
        available_intervals=first_left)
rows = [dict(source_frame=i,partition='selection' if i<120 else 'same_clip_holdout',phase=phase(i),
             body_proxy_clearance_mm=prior[i]['body_proxy_clearance_mm'], base_yaw_deg=np.degrees(d['base'][i,2]),
             baseline_joint_step_deg=prior[i]['joint_step_deg'], mechanical_margin_deg=float(np.min(margins[i])),
             solver_margin_deg=float(np.min(solver_margin[i]))) for i in frames]
for side in data:
    v = data[side]
    valid = v['valid']
    target, fk, source = [v[k].copy() for k in ('target','fk','source')]
    source[~valid] = np.nan
    fk[~valid] = np.nan
    relative = target[:,:3,:3].transpose(0,2,1) @ fk[:,:3,:3]
    rotvec = np.full((len(frames),3), np.nan)
    rotvec[valid] = Rotation.from_matrix(relative[valid]).as_rotvec(degrees=True)
    candidates = {key:geodesic(R.T @ relative) for key,R in rotations.items()}
    picked = min(candidates, key=lambda key: stats(candidates[key][:120])['p95'])
    metrics = dict(svd_center_to_source_mm=np.linalg.norm(target[:,:3,3]-source[:,:3,3],axis=-1)*1e3,
                   fk_pos_mm=np.linalg.norm(fk[:,:3,3]-target[:,:3,3],axis=-1)*1e3,
                   fk_orientation_deg=candidates['identity'],
                   fk_closure_vs_physical_deg=angle(fk[:,:3,1],v['mech']),
                   svd_vs_source_frame_deg=geodesic(source[:,:3,:3].transpose(0,2,1) @ target[:,:3,:3]))
    for k, name in enumerate(axis_names):
        metrics[f'raw_source_to_svd_{name}_deg'] = angle(v['raw'][:,:,k],target[:,:3,k])
        metrics[f'orthogonal_source_to_svd_{name}_deg'] = angle(source[:,:3,k],target[:,:3,k])
        metrics[f'svd_to_fk_{name}_deg'] = angle(target[:,:3,k],fk[:,:3,k])
        metrics[f'target_local_rotvec_{name}_deg'] = rotvec[:,k]
        metrics[f'svd_to_fk_unsigned_{name}_deg'] = np.minimum(metrics[f'svd_to_fk_{name}_deg'],180-metrics[f'svd_to_fk_{name}_deg'])
    idx = [selected.index(j) for j in (arms if side=='right' else left)]
    joint_labels = [all_names[selected[k]] for k in idx]
    metrics['min_arm_URDF_margin_deg'] = np.min(margins[:,idx], axis=-1)
    result = dict(valid_rows=int(valid.sum()), selected_static_hypothesis=picked)
    if side=='left':
        for mode, ind in independent.items():
            metrics[f'{mode}_ik_pos_mm'] = np.linalg.norm(ind[:,:3,3]-target[:,:3,3],axis=-1)*1e3
            metrics[f'{mode}_ik_ori_deg'] = geodesic(target[:,:3,:3].transpose(0,2,1) @ ind[:,:3,:3])
            lo, hi = left_limits.T
            iq = independent_q[mode]
            metrics[f'{mode}_ik_min_URDF_margin_deg'] = np.degrees(np.min(np.minimum(iq-lo,hi-iq),axis=1))
            metrics[f'{mode}_ik_max_step_deg'] = np.r_[0.,np.degrees(np.max(np.abs(np.diff(iq,axis=0)),axis=1))]
    metrics['arm_mechanical_margin_near_zero'] = (margins[:,idx].min(axis=1) < .1).astype(float)
    for split, mask in [('selection',frames<120),('holdout',frames>=120),('all',frames>=0)]:
        result[split] = dict(metrics={k:stats(x[mask & valid]) for k,x in metrics.items()},
                             candidates={k:stats(x[mask & valid]) for k,x in candidates.items()},
                             near_limit_counts=dict(zip(joint_labels,np.sum(margins[mask & valid][:,idx]<.1,axis=0).tolist())))
    bad = frames[valid & (metrics['fk_orientation_deg'] > 45)]
    result['first_orientation_over_45_deg_frame'] = int(bad[0]) if len(bad) else None
    result['bad_rows_over_45_deg'] = int(len(bad))
    summary[side] = result
    for i in frames:
        r = rows[i]
        r[f'{side}_valid'] = bool(valid[i])
        r[f'{side}_closest_URDF_arm_joint'] = joint_labels[np.argmin(margins[i,idx])]
        for k,x in {**metrics,**{f'diagnostic_local_rotation_{k}_deg':v for k,v in candidates.items()}}.items():
            r[f'{side}_{k}'] = x[i] if valid[i] else np.nan
        for mode, matrix in [('source',source),('target',target),('actual_Q_FK',fk)]:
            for m,n in np.ndindex(3,4):
                r[f'{side}_{mode}_{m}{n}'] = matrix[i,m,n]
        for k,j in zip(idx,joint_labels):
            r[j+'_rad'] = d['arm'][i,k]
            r[j+'_URDF_margin_deg'] = margins[i,k]
for i in frames:
    for mode in independent:
        for k in range(6):
            rows[i][f'left_independent_{mode}_joint{k+1}_rad'] = independent_q[mode][i,k]
with (a.out/'axis_frames.csv').open('w',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
(a.out/'axis_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
np.savez_compressed(a.out/'axis_poses.npz', frames=frames, q=commands, joint_names=d['joint_names'], base=d['base'],
                    independent_bounded_q=independent_q['bounded'], object=t['T_world_object'],
                    **{side+'_'+k:v for side,x in data.items() for k,v in x.items()})
print('verified same-frame public baseline readback against saved position and orientation, both sides')
