from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT = ROOT / 'examples/r1_multicontact/runs/pixel-umi-ear-20261118/delay_physics_ab'
PACKAGE = ROOT / 'examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package'
with np.load(PACKAGE / 'paired_targets.npz', allow_pickle=False) as z:
    frames = z['src_frames'].astype(int)
    ref_pad = z['T_world_pad'].astype(float)
    ref_object = z['T_world_object'].astype(float)
    fps = float(np.asarray(z['video_fps']).reshape(-1)[0])
traces = {name: np.load(OUT / name / 'physics/multicontact_trace.npz', allow_pickle=False)
          for name in ('A', 'B')}
pilots = {name: np.load(OUT / name / 'physics/contact_probe/multicontact_trace.npz', allow_pickle=False)
          for name in ('A', 'B')}
for name, z in traces.items():
    assert np.array_equal(z['source_frames'], frames), (name, 'source frame mismatch')
assert np.array_equal(traces['A']['arm_joint_indices'], traces['B']['arm_joint_indices'])
assert np.array_equal(traces['A']['sim_time_s'], traces['B']['sim_time_s'])
assert np.array_equal(traces['A']['arm_joint_targets_native'], traces['B']['arm_joint_targets_native'])
assert np.array_equal(traces['A']['source_pad'], traces['B']['source_pad'])
assert np.array_equal(traces['A']['commanded_pad'], traces['B']['commanded_pad'])
assert np.array_equal(traces['A']['source_pad'], ref_pad)
assert np.array_equal(pilots['A']['source_frames'], pilots['B']['source_frames'])
assert np.array_equal(pilots['A']['arm_joint_targets'], pilots['B']['arm_joint_targets'])
assert np.array_equal(pilots['A']['bilateral_substeps'], pilots['B']['bilateral_substeps'])

indices = traces['A']['arm_joint_indices'].astype(int)
native = traces['A']['arm_joint_targets_native']
times = traces['A']['sim_time_s']
first_contact = int(pilots['A']['source_frames'][np.flatnonzero(pilots['A']['bilateral_substeps'] > 0)[0]])
last_contact = int(pilots['A']['source_frames'][np.flatnonzero(pilots['A']['bilateral_substeps'] > 0)[-1]])
phase_masks = {
    'pre_contact_free_space': frames < first_contact,
    'grasp_transport_interaction': (frames >= first_contact) & (frames <= 824),
    'release_gate_and_support': (frames >= 825) & (frames <= 827),
    'measured_open_withdrawal': frames == 828,
    'post_release_free_space': frames > 828,
}

def pose_error(actual, reference):
    pos = np.linalg.norm(actual[:,:3,3]-reference[:,:3,3],axis=1)*1000.
    ang = np.rad2deg(Rotation.from_matrix(actual[:,:3,:3] @ reference[:,:3,:3].transpose(0,2,1)).magnitude())
    return pos, ang

def summary(z):
    q = z['q_actual'][:, indices]
    cmd = z['arm_joint_targets']
    qerr = np.rad2deg(q-native)
    qv = np.gradient(q, times, axis=0)
    qjerk = np.gradient(np.gradient(np.gradient(q, times, axis=0), times, axis=0), times, axis=0)
    cmdv = np.gradient(cmd, times, axis=0)
    cmdjerk = np.gradient(np.gradient(np.gradient(cmd, times, axis=0), times, axis=0), times, axis=0)
    pos, ang = pose_error(z['actual_pad'], ref_pad)
    obj_pos, obj_ang = pose_error(z['actual_object'], ref_object)
    bilateral = z['bilateral_substeps'] > 0
    object_z = z['actual_object'][:,2,3]
    held = np.flatnonzero(bilateral)
    slip = None
    if len(held):
        rel = np.linalg.inv(z['actual_pad'][held]) @ z['actual_object'][held]
        slip_pos = np.linalg.norm(rel[:,:3,3]-rel[0,:3,3],axis=1)*1000.
        slip_ang = np.rad2deg(Rotation.from_matrix(rel[:,:3,:3] @ rel[0,:3,:3].T).magnitude())
        slip = {'relative_translation_p95_mm':float(np.quantile(slip_pos,.95)),
                'relative_translation_max_mm':float(slip_pos.max()),
                'relative_rotation_p95_deg':float(np.quantile(slip_ang,.95)),
                'relative_rotation_max_deg':float(slip_ang.max())}
    def moments(x, mask):
        v = np.asarray(x)[mask]
        if not len(v): return None
        return {'p95_abs':float(np.quantile(np.abs(v),.95)), 'max_abs':float(np.abs(v).max())}
    actual_speed = np.rad2deg(qv)
    actual_jerk = np.rad2deg(qjerk)
    command_speed = np.rad2deg(cmdv)
    command_jerk = np.rad2deg(cmdjerk)
    result = {
        'source_frames':[int(frames[0]),int(frames[-1])], 'sim_seconds':float(times[-1]),
        'joint_indices':indices.tolist(),
        'joint_actual_vs_native_rmse_deg':float(np.sqrt(np.mean(qerr*qerr))),
        'joint_actual_vs_native_p95_abs_deg':float(np.quantile(np.abs(qerr),.95)),
        'joint_actual_vs_native_max_abs_deg':float(np.abs(qerr).max()),
        'actual_pad_vs_same_original_ee_reference':{
            'position_rmse_mm':float(np.sqrt(np.mean(pos*pos))),
            'position_p95_mm':float(np.quantile(pos,.95)), 'position_max_mm':float(pos.max()),
            'orientation_p95_deg':float(np.quantile(ang,.95)), 'orientation_max_deg':float(ang.max())},
        'actual_object_vs_pair':{'position_p95_mm':float(np.quantile(obj_pos,.95)),
            'position_max_mm':float(obj_pos.max()),'orientation_p95_deg':float(np.quantile(obj_ang,.95))},
        'actual_joint_speed_abs_p95_deg_s':float(np.quantile(np.abs(actual_speed),.95)),
        'actual_joint_speed_abs_max_deg_s':float(np.abs(actual_speed).max()),
        'actual_joint_jerk_abs_p95_deg_s3':float(np.quantile(np.abs(actual_jerk),.95)),
        'actual_joint_jerk_abs_max_deg_s3':float(np.abs(actual_jerk).max()),
        'command_joint_speed_abs_p95_deg_s':float(np.quantile(np.abs(command_speed),.95)),
        'command_joint_speed_abs_max_deg_s':float(np.abs(command_speed).max()),
        'command_joint_jerk_abs_p95_deg_s3':float(np.quantile(np.abs(command_jerk),.95)),
        'command_joint_jerk_abs_max_deg_s3':float(np.abs(command_jerk).max()),
        'max_command_step_deg_per_frame':float(np.rad2deg(np.abs(np.diff(cmd,axis=0))).max()),
        'command_step_violations_over_10deg_per_frame':int((np.abs(np.diff(cmd,axis=0))>np.deg2rad(10.)+1e-7).sum()),
        'lift_peak_from_start_mm':float((object_z-object_z[0]).max()*1000.),
        'lift_while_bilateral_peak_mm':None if not len(held) else float((object_z[held]-object_z[0]).max()*1000.),
        'contact_frames':int(bilateral.sum()), 'held_support_frames':int((z['held_support_impulse']>0).sum()),
        'release_authorized_frames':frames[np.flatnonzero(z['authorized_release'])].tolist(),
        'measured_open_frames':frames[np.flatnonzero(z['measured_opening'])].tolist(),
        'withdrawal_clear_frames':frames[np.flatnonzero(z['withdrawal_clear'])].tolist(),
        'robot_support_collision_frames':int((z['support_collision_substeps']>0).sum()),
        'grasp_slip':slip,
        'delay_effective_joint_frames':int(z['delay_effective'].sum()),
        'delay_effective_frames_by_joint':{str(int(idx)):int(z['delay_effective'][:,j].sum()) for j,idx in enumerate(indices)},
        'delay_effective_source_frames':frames[np.flatnonzero(np.any(z['delay_effective'],axis=1))].tolist(),
        'delay_requested_peak_ms_by_joint':{str(int(idx)):float(1000*z['delay_requested_s'][:,j].max()) for j,idx in enumerate(indices)},
        'delay_slew_rejected_joint_frames':int(z['delay_rejected_slew'].sum()),
        'phase_metrics':{},
    }
    for name, mask in phase_masks.items():
        result['phase_metrics'][name] = {
            'frames':int(mask.sum()),
            'joint_actual_vs_native_rmse_deg':None if not mask.any() else float(np.sqrt(np.mean(qerr[mask]**2))),
            'joint_actual_vs_native_p95_abs_deg':moments(qerr,mask),
            'actual_pad_position_error_mm':moments(pos,mask),
            'actual_pad_orientation_error_deg':moments(ang,mask),
            'actual_joint_speed_deg_s':moments(actual_speed,mask),
            'actual_joint_jerk_deg_s3':moments(actual_jerk,mask),
            'contact_frames':int((bilateral & mask).sum()),
            'delay_changed_joint_frames':int(z['delay_effective'][mask].sum()),
        }
    return result, (q,cmd,qerr,actual_speed,actual_jerk,command_speed,command_jerk,pos,ang)

metrics={}
arrays={}
for name,z in traces.items(): metrics[name],arrays[name]=summary(z)
metrics['paired_input_checks']={
    'source_frame_count':int(len(frames)), 'source_frames_equal':True, 'physical_clock_equal':True,
    'native_ik_joint_targets_bitwise_equal':True, 'original_pad_reference_equal':True,
    'pilot_command_and_contact_evidence_equal':True, 'pilot_first_bilateral_source_frame':first_contact,
    'pilot_last_bilateral_source_frame':last_contact, 'package_fps':fps,
    'playback_speed':0.5, 'playback_fps':float(traces['A']['playback_fps'])}

with (OUT/'per_frame_metrics.csv').open('w',newline='') as f:
    w=csv.writer(f)
    header=['source_frame','sim_time_s','phase','pilot_bilateral_A','pilot_bilateral_B',
        'A_contact_substeps','B_contact_substeps','A_support_impulse_Ns','B_support_impulse_Ns',
        'A_release_authorized','B_release_authorized','A_measured_open','B_measured_open',
        'A_withdrawal_clear','B_withdrawal_clear','A_robot_support_collision_steps','B_robot_support_collision_steps',
        'A_pad_position_error_mm','B_pad_position_error_mm','A_pad_orientation_error_deg','B_pad_orientation_error_deg',
        'A_object_z_m','B_object_z_m','B_delay_changed_joint_count','B_delay_slew_rejected_joint_count']
    for name in ('A','B'):
        header += [f'{name}_q_actual_{i}' for i in indices]
        header += [f'{name}_q_native_{i}' for i in indices]
        header += [f'{name}_q_command_{i}' for i in indices]
        header += [f'{name}_q_actual_speed_{i}_deg_s' for i in indices]
        header += [f'{name}_q_actual_jerk_{i}_deg_s3' for i in indices]
        header += [f'{name}_q_command_speed_{i}_deg_s' for i in indices]
        header += [f'{name}_q_command_jerk_{i}_deg_s3' for i in indices]
    w.writerow(header)
    for k, frame in enumerate(frames):
        if frame < first_contact: phase='pre_contact_free_space'
        elif frame <= 824: phase='grasp_transport_interaction'
        elif frame <= 827: phase='release_gate_and_support'
        elif frame == 828: phase='measured_open_withdrawal'
        else: phase='post_release_free_space'
        p=[]
        for name in ('A','B'):
            q,cmd,qerr,av,aj,cv,cj,pe,ae=arrays[name]
            p += [q[k].tolist(),native[k].tolist(),cmd[k].tolist(),av[k].tolist(),aj[k].tolist(),cv[k].tolist(),cj[k].tolist()]
        row=[int(frame),float(times[k]),phase,
            int(pilots['A']['bilateral_substeps'][k]),int(pilots['B']['bilateral_substeps'][k]),
            int(traces['A']['bilateral_substeps'][k]),int(traces['B']['bilateral_substeps'][k]),
            float(traces['A']['held_support_impulse'][k]),float(traces['B']['held_support_impulse'][k]),
            bool(traces['A']['authorized_release'][k]),bool(traces['B']['authorized_release'][k]),
            bool(traces['A']['measured_opening'][k]),bool(traces['B']['measured_opening'][k]),
            bool(traces['A']['withdrawal_clear'][k]),bool(traces['B']['withdrawal_clear'][k]),
            int(traces['A']['support_collision_substeps'][k]),int(traces['B']['support_collision_substeps'][k]),
            float(arrays['A'][7][k]),float(arrays['B'][7][k]),float(arrays['A'][8][k]),float(arrays['B'][8][k]),
            float(traces['A']['actual_object'][k,2,3]),float(traces['B']['actual_object'][k,2,3]),
            int(traces['B']['delay_effective'][k].sum()),int(traces['B']['delay_rejected_slew'][k].sum())]
        for group in p: row.extend(group)
        w.writerow(row)

(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
print(json.dumps(metrics,indent=2))