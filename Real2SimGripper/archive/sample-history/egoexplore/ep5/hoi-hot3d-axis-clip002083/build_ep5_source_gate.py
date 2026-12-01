#!/usr/bin/env python3
"""Rebuild the isolated EP5 contact gate from existing saved source/physics traces."""
from pathlib import Path
import json
import numpy as np

EP=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5')
OUT=Path(__file__).resolve().parent
SUMMARY=json.loads((EP/'hoi-source-map.9cR4ka/source_map_summary.json').read_text())
CAND=np.load(EP/'hoi-source-map.9cR4ka/source_to_r1_pad_candidates.npz',allow_pickle=True)
LEGACY=np.load(EP/'replay-oven-agile.fill-high/dense_pad_diagnostic.npz',allow_pickle=True)
TRACE=np.load(EP/'hoi-module-fixedep.4Uwlnf/hermite/exec_trace.npz',allow_pickle=True)

def stats(x):
    a=np.asarray(x,dtype=float)
    return {k:round(float(f(a)),4) for k,f in [('median',np.median),('p95',lambda a:np.percentile(a,95)),('max',np.max)]}

def orientation_error(A,B):
    c=(np.trace(A.T@B)-1)*0.5
    return float(np.degrees(np.arccos(np.clip(c,-1,1))))

windows={}
for lo,hi in ((447,467),(499,520),(584,600)):
    ids=np.flatnonzero((CAND['source_frames']>=lo)&(CAND['source_frames']<=hi))
    win={'frames':[lo,hi],'hands':{}}
    for side,s in (('left',0),('right',1)):
        audit=SUMMARY['coverage_and_fixture_readback'][f'{lo}-{hi}'][side]
        candidate=CAND['T_world_pad_candidate'][ids,s]
        wrist=CAND['world_wrist'][ids,s]
        actual=TRACE['actual_pad'][ids]
        pos=np.linalg.norm(actual[:,:3,3]-candidate[:,:3,3],axis=1)*1000
        rot=np.array([orientation_error(a[:3,:3],b[:3,:3]) for a,b in zip(actual,candidate)])
        candidate_wrist=np.linalg.norm(candidate[:,:3,3]-wrist,axis=1)*1000
        actual_wrist=np.linalg.norm(actual[:,:3,3]-wrist,axis=1)*1000
        old_diff=float(np.max(np.abs(candidate-LEGACY['T_world_pad'][ids])))
        win['hands'][side]={
            'valid_frames':audit['valid_frames'],
            'direct_joint_observation_frames':audit['direct_keypoint_frames'],
            'missing_fill_frames':audit['missing_fill_frames'],
            'L4_tactile_frames':audit['tactile_L4_nonzero_frames'],
            'accepted_anchor_frames':audit['accepted_anchor_frames'],
            'same_frame_reprojection_median_px':audit['same_frame_2d_reprojection_median_p50_px'],
            'worst_per_frame_reprojection_p95_px':audit['same_frame_2d_reprojection_worst_p95_px'],
            'candidate_vs_actual_R1_pad_position_mm':stats(pos),
            'candidate_vs_actual_R1_pad_orientation_deg':stats(rot),
            'candidate_pad_center_vs_decoded_J0_mm':stats(candidate_wrist),
            'actual_pad_center_vs_decoded_J0_mm':stats(actual_wrist),
            'max_abs_delta_to_existing_dense_reference':old_diff,
            'safe_direct_contact_target':audit['safe_direct_contact_target']}
    windows[f'{lo}-{hi}']=win

out={
    'scope':'EP5 source gate only. No HOT3D fitted transform is applied and no shared source or frozen physics pair is changed.',
    'current_EgoFound3R_candidate':{
        'input':'/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven/hands/joint_xyz_cam.npy',
        'frames':[303,720],'exact_video_frame_index':True,
        'pose':'decoded 21-joint xyz in camera coordinates, converted to local-floor world before pad synthesis',
        'pad_synthesis':'Current builder transforms camera joints to world and calls svd_gripper_pose(J0,J4,J8,human_side). It already uses decoded MANO root/thumb/index and never treats wrist_xform transl as J0.',
        'existing_right_reference':'Candidate matches the saved dense right path exactly for F427–498; measured F447–467 max pose-matrix delta is zero.',
        'per_frame_provenance':'Source frame, human hand, source type, quality, mocap brackets, and alpha remain in source_to_r1_pad_candidates.npz.'},
    'mocap_right_wrist_path':{
        'quality_interval':'native through F427; quality-filled linear/SLERP from F428 onward, excluded',
        'F447_467':'outside native-quality interval for all 21 frames; direct candidate is EgoFound3R right J0/J4/J8',
        'wrist_is_pad':'No; a wrist point and pad center differ by candidate_pad_center_vs_decoded_J0_mm in the window metrics.'},
    'windows':windows,
    'same_side_right_fit':{
        'training_frames':SUMMARY['same_side_right_registration_holdout']['training_frames'],
        'heldout_frames':SUMMARY['same_side_right_registration_holdout']['heldout_frames'],
        'after_fit_holdout':SUMMARY['same_side_right_registration_holdout']['after_holdout'],
        'position_fit_justified':SUMMARY['same_side_right_registration_holdout']['position_fit_justified'],
        'full_pose_fit_justified':SUMMARY['same_side_right_registration_holdout']['full_pose_fit_justified']},
    'contact_gate':SUMMARY['contact_gate'],
    'verdict':'No new EP5 source target passes. The HOT3D finding does not affect this candidate because EP5 already supplies decoded J0/J4/J8. Preserve fixed bottle-frame T_pad_object and closed grip during carry; release only on measured R1 support/load. AGILE new contact target remains pending its own source-object-axis and executed-pad calibration.',
    'independent_upright_C_from_parent':{
        'path':'/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-release-upright.gq0rgtuc',
        'reported':'F592 before actual object/wrist and input unchanged. Event audit passes: max carry slip 1.1866 mm (baseline 0.3853 mm; 10 mm limit); support F601–603 before F604 opens; tilt 10.003°→0.391°; peak lateral motion 23.716→0.631 mm; final drift 0; end coordinate error 2.113 mm.',
        'scope':'Mechanical release correction only; it adds no source hand target.'},
    'code_references':{
        'candidate_builder':'/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-source-map.9cR4ka/build_source_map_candidates.py:22,31-41',
        'pad_svd':'/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-source-map.9cR4ka/cb_svd_retarget.py:46-74',
        'source_summary':'/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-source-map.9cR4ka/source_map_summary.json'}}
path=OUT/'ep5_source_gate.json'
path.write_text(json.dumps(out,indent=2)+'\n')
print('wrote',path)
for win in windows:
    right=windows[win]['hands']['right']
    print(win,'right direct',right['direct_joint_observation_frames'],'pos p95',right['candidate_vs_actual_R1_pad_position_mm']['p95'],'rot p95',right['candidate_vs_actual_R1_pad_orientation_deg']['p95'])