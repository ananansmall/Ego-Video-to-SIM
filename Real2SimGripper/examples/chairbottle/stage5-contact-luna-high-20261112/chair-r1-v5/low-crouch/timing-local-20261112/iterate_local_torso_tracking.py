"""Iterate only around measured torso violations, keeping the source clock."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'package', 'reference_plan', 'baseline_plan', 'baseline_trace', 'runner', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--iterations', type=int, default=6)
    p.add_argument('--lead', type=int, default=1)
    p.add_argument('--rate', type=float, default=.65)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False)
    plan = dict(np.load(args.baseline_plan, allow_pickle=False))
    ref = np.load(args.reference_plan, allow_pickle=False)
    if str(ref['package_sha256']) != str(plan['package_sha256']) or not np.array_equal(ref['source_frames'],plan['source_frames']):
        raise ValueError('Reference plan differs in package or frames')
    desired = ref['tracking_reference_q']
    mask = np.convolve(ref['tracking_reference_mask'].astype(int), np.ones(13), mode='same') > 0
    caps = np.radians(json.loads((args.package/'geometry.json').read_text())['torso_pitch_limit_deg'])
    pitch = np.array([[1.,0.,0.],[1.,1.,0.],[1.,1.,-1.]])
    joints = plan['arm_joint_indices']
    lo, hi = plan['joint_limits_rad'].T
    q = plan['arm_joint_targets'].copy()
    observed = np.load(args.baseline_trace, allow_pickle=False)['q_actual'][:,joints]
    idx = np.minimum(np.arange(len(q))+args.lead,len(q)-1)
    for iteration in range(args.iterations):
        increment = (desired - observed)[idx]
        q[mask] += args.rate*np.clip(increment[mask], -.035, .035)
        np.clip(q, lo, hi, out=q)
        q[:,6:9] = np.clip(q[:,6:9]@pitch.T,-caps,caps)@np.linalg.inv(pitch).T
        directory = args.output/f'iter-{iteration+1:02d}'
        directory.mkdir()
        plan['arm_joint_targets'] = q.copy()
        np.savez_compressed(directory/'ik_plan.npz', **plan)
        with (directory/'run.log').open('w') as log:
            subprocess.run([sys.executable,str(args.runner),str(args.source),str(args.package),
                            str(directory/'ik_plan.npz'),str(directory/'replay'),'--measure-only'],
                           check=True,stdout=log,stderr=subprocess.STDOUT)
        with np.load(directory/'replay/exec_trace.npz', allow_pickle=False) as t:
            observed = t['q_actual'][:,joints].copy()
            hits = t['contact_impulses']
            support = np.flatnonzero(hits[:,3]>1e-6)
            use = (t['bilateral']>0)&(hits[:,2:]<=1e-6).all(1)&(np.arange(len(hits))<(support[0] if len(support) else len(hits)))
            rel = t['actual_gripper_object'][use]
        v = json.loads((directory/'replay/verdict.json').read_text())
        print(iteration+1,v['max_torso_pitch_substep_deg'],v['first_lift_with_bilateral_source_frame'],
              v['measured_open_source_frame'],v['final_15_frame_drift_mm'],v['final_place_xy_error_mm'],
              (np.linalg.norm(rel[:,:3,3]-rel[0,:3,3],axis=1).max()*1000.,
               np.degrees(Rotation.from_matrix(rel[0,:3,:3].T@rel[:,:3,:3]).magnitude().max())) if len(rel) else None,
              flush=True)


if __name__=='__main__':
    main()
