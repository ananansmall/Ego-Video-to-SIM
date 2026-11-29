"""Audit the executed grasp against the source hand directions and physical trace."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SOURCE = Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/pickplace_456483158')


def unit(vectors):
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-8):
        raise ValueError('Invalid reference directions')
    return vectors/norm


def angles(vectors, reference, unsigned=False):
    cosine = vectors @ reference
    if unsigned:
        cosine = np.abs(cosine)
    return np.degrees(np.arccos(np.clip(cosine, -1., 1.)))


def source_directions(world_R, first, last):
    joints=np.load(SOURCE/'hands/joint_xyz_world.npy')[:,1]
    valid=np.load(SOURCE/'hands/valid.npy')[:,1]
    if not 0 <= first <= last < len(joints):
        raise ValueError('Reference window is outside the original source video')
    observed=valid[first:last+1] & np.isfinite(joints[first:last+1]).all(axis=(1,2))
    if observed.sum()<3:
        raise ValueError('Too few valid source hand samples')
    wrist, thumb, index=np.moveaxis(joints[first:last+1][observed][:,[0,4,8]]@world_R.T,1,0)
    y=unit(index-thumb)
    x=(thumb+index)/2-wrist
    x=unit(x-np.sum(x*y,axis=1)[:,None]*y)
    xr=unit(x.mean(0))
    aligned_y=y*np.where((y@y[0])>=0,1.,-1.)[:,None]
    yr=unit(aligned_y.mean(0))
    spread=np.array([np.quantile(angles(x,xr),.95),np.quantile(angles(y,yr,unsigned=True),.95)])
    return xr,yr,spread,int(observed.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--reference-window', type=int, nargs=2, required=True)
    parser.add_argument('--reference-margin-deg', type=float, required=True)
    parser.add_argument('--torso-limit-deg', type=float, nargs=3, required=True)
    args = parser.parse_args()
    first, last = args.reference_window
    margin = args.reference_margin_deg
    if not np.isfinite([margin,*args.torso_limit_deg]).all() or margin < 0:
        parser.error('Angle limits must be finite and reference allowance must be nonnegative')
    root=args.run
    meta=json.loads((root/'geometry.json').read_text())
    physical=json.loads((root/'verdict.json').read_text())
    plan_path=root/'grasp_plan.json'
    plan=json.loads(plan_path.read_text()) if plan_path.exists() else None
    world_R=np.asarray(meta['heading']) @ np.asarray(meta['gravity_to_sim'])
    xr,yr,reference_spread,observed_count=source_directions(world_R,first,last)
    limit=reference_spread+margin

    with np.load(root/'exec_trace.npz') as trace:
        frames=trace['source_frame']
        bilateral=trace['bilateral_substeps']
        contact=trace['contact_impulses']
        if 'pad_R_world' not in trace or 'opposed_face_substeps' not in trace:
            raise ValueError('Replay lacks measured grasp rotations and contact faces. Re-run the physical replay.')
        lift=(bilateral>0)&(contact[:,2:5]<=1e-6).all(1)
        first_lift=np.flatnonzero(lift)
        stop=first_lift[0] if len(first_lift) else 0
        pickup=(np.arange(len(frames))<stop)&(bilateral>0)&(contact[:,2]>1e-6)
        chair=np.flatnonzero((contact[:,3]>1e-6)&(np.arange(len(frames))>stop))
        transfer=(bool(len(first_lift))&(np.arange(len(frames))>=stop)
                  &(np.arange(len(frames))<(chair[0] if len(chair) else len(frames))))
        rot=trace['pad_R_world']
        approach=angles(rot[:,:,0],xr)
        opening=angles(rot[:,:,1],yr,unsigned=True)
        opposed=trace['opposed_face_substeps']
        ik=trace['ik_err']*np.array([1000.,180./np.pi])
        pad_error=np.linalg.norm(trace['pad_actual']-trace['pad_target'],axis=1)*1000
        moving=np.linalg.norm(np.diff(trace['base_xy'],axis=0,prepend=trace['base_xy'][:1]),axis=1)>1e-5
        if 'base_xy_target' in trace:
            base_ref=trace['base_xy_target']
            moving &= np.linalg.norm(np.diff(base_ref,axis=0,prepend=base_ref[:1]),axis=1)>1e-5
        moving_hold=lift&moving
        relative=np.einsum('ni,nij->nj',trace['object_pose'][:,:3]-trace['pad_actual'],rot)
        carry_drift=np.linalg.norm(relative-relative[stop],axis=1)*1000 if len(first_lift) else np.full(len(frames),np.nan)
        box_R=Rotation.from_quat(trace['object_pose'][:,[4,5,6,3]]).as_matrix()
        relative_R=np.swapaxes(rot,1,2)@box_R
        carry_rotation=(np.degrees(Rotation.from_matrix(relative_R[stop].T@relative_R).magnitude())
                        if len(first_lift) else np.full(len(frames),np.nan))
        chair_load=trace['chair_vertical_impulse_ns'] if 'chair_vertical_impulse_ns' in trace else np.full(len(frames),np.nan)
        chair_threshold=trace['chair_load_threshold_ns'] if 'chair_load_threshold_ns' in trace else np.full(len(frames),np.nan)
        chair_loaded=chair_load>=chair_threshold
        chair_loaded_with_grasp=chair_loaded&(bilateral>0)
        handoff=np.flatnonzero(np.convolve(chair_loaded_with_grasp,np.ones(3,dtype=int),mode='valid')==3)+2
        open_command=physical.get('first_open_command_frame')
        jaw_actual=trace['gripper_actual'] if 'gripper_actual' in trace else np.full((len(frames),2),np.nan)
        actual_open=[]
        if open_command is not None and np.isfinite(jaw_actual).all():
            closed=np.median(jaw_actual[open_command-3:open_command],axis=0)
            actual_open=np.flatnonzero((frames>=open_command)&np.all(jaw_actual>=closed+.001,axis=1))
        chair_only=trace['chair_only_substeps']==trace['physics_substeps']
        first_tail=int(np.flatnonzero(~chair_only)[-1]+1) if (~chair_only).any() else 0
        chair_only_tail_s=(int(trace['physics_substeps'][first_tail:].sum())/250)
    both_frames=int(pickup.sum())
    error_p95=([float(np.quantile(v[pickup],.95)) for v in (approach,opening)]
               if both_frames else [None,None])
    face_ratio=float(opposed[pickup].sum()/bilateral[pickup].sum()) if both_frames else 0.
    hold=np.convolve(pickup.astype(int),np.ones(3,dtype=int),mode='valid')
    settled=bool(np.any(hold==3))
    continuous=bool(len(first_lift) and transfer.any() and (bilateral[transfer]>0).all())
    torso_ok=bool(np.all(np.asarray(physical['torso_pitch_peak_deg'])<=args.torso_limit_deg))
    reference_ok=bool(both_frames and np.all(np.asarray(error_p95)<=limit))
    maximum_drift=float(carry_drift[transfer].max()) if transfer.any() else None
    maximum_rotation=float(carry_rotation[transfer].max()) if transfer.any() else None
    drift_limit=.4*min(plan['box_half_size_m'])*1000 if plan is not None else None
    retention_ok=bool(continuous and maximum_drift is not None and (drift_limit is None or maximum_drift<=drift_limit))
    handoff_ok=bool(len(handoff) and open_command is not None and handoff[0]<open_command
                    and len(actual_open) and actual_open[0]>=open_command)
    report=dict(reference_window=args.reference_window,reference_valid_frames=observed_count,
                reference_approach=xr.tolist(),reference_opening_axis=yr.tolist(),
                reference_angle_spread_p95_deg=reference_spread.tolist(),
                reference_margin_deg=margin, reference_acceptance_cone_deg=limit.tolist(),
                prelift_bilateral_frames=both_frames,
                approach_error_p95_deg=error_p95[0],opening_axis_error_p95_deg=error_p95[1],
                source_pose_pass=reference_ok,
                three_consecutive_pre_lift_bilateral_frames=settled,
                bilateral_each_frame_from_lift_to_chair=bool(len(chair) and continuous),
                bilateral_each_frame_until_chair_or_run_end=continuous,
                carry_frames_with_missing_bilateral=int((transfer & (bilateral==0)).sum()),
                first_bilateral_frame=int(frames[np.flatnonzero(bilateral)[0]]) if bilateral.any() else None,
                first_bilateral_airborne_frame=int(frames[stop]) if len(first_lift) else None,
                moving_bilateral_airborne_frames=int(moving_hold.sum()),
                peak_in_gripper_center_drift_mm=maximum_drift,peak_in_gripper_rotation_deg=maximum_rotation,
                in_gripper_center_drift_limit_mm=drift_limit,retention_pass=retention_ok,
                first_chair_contact_frame=int(frames[chair[0]]) if len(chair) else None,
                first_sustained_chair_load_while_grasped_frame=int(frames[handoff[0]]) if len(handoff) else None,
                first_open_command_frame=open_command,
                first_measured_open_frame=int(frames[actual_open[0]]) if len(actual_open) else None,
                handoff_pass=handoff_ok,chair_only_tail_s=chair_only_tail_s,
                ik_position_p95_mm=float(np.quantile(ik[:,0],.95)),
                ik_rotation_p95_deg=float(np.quantile(ik[:,1],.95)),
                executed_pad_position_p95_mm=float(np.quantile(pad_error,.95)),
                opposed_face_fraction_pre_lift=face_ratio,opposed_face_pass=face_ratio>=.95,
                torso_limit_deg=args.torso_limit_deg,torso_peak_deg=physical['torso_pitch_peak_deg'],
                torso_pass=torso_ok,physical_transfer_pass=physical['pass'])
    report['physical_grasp_and_placement_pass']=bool(settled and retention_ok and face_ratio>=.95
                                                    and (plan is None or handoff_ok) and torso_ok and physical['pass'])
    report['grasp_pose_acceptance_pass']=bool(reference_ok and report['physical_grasp_and_placement_pass'])
    if plan is not None and 'held_object_in_pad' in plan:
        held=np.asarray(plan['held_object_in_pad'])
        report['fixed_pickup_replay_error_mm']=float(np.linalg.norm(relative[125]-held[:3,3])*1000)
        report['fixed_pickup_replay_error_deg']=float(np.degrees(
            Rotation.from_matrix(held[:3,:3].T@relative_R[125]).magnitude()))
    (root/'grasp_pose_verdict.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savetxt(root/'grasp_pose_frames.csv',
               np.c_[frames,pickup,approach,opening,bilateral,opposed,moving_hold,carry_drift,
                     contact[:,2:4],chair_load,chair_threshold,jaw_actual,chair_only,ik,pad_error,carry_rotation],
               delimiter=',',fmt=['%d','%d','%.4f','%.4f','%d','%d','%d']+['%.5f']*7+['%d']+['%.5f']*4,
               header=('source_frame,prelift_grasp,approach_error_deg,opening_axis_error_deg,bilateral_substeps,'
                       'opposed_face_substeps,moving_bilateral_airborne,case_center_drift_in_pad_mm,'
                       'table_impulse_ns,chair_impulse_ns,chair_vertical_impulse_ns,chair_load_threshold_ns,'
                       'finger1_q_m,finger2_q_m,chair_only,ik_position_error_mm,ik_rotation_error_deg,executed_pad_error_mm,'
                       'case_rotation_change_in_pad_deg'),
               comments='')
    print(json.dumps(report,indent=2))
    if not report['grasp_pose_acceptance_pass']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
