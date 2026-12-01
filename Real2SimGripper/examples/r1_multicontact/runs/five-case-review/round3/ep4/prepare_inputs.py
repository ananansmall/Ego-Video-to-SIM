"""Prepare ep4 Stage 0 from measured EF3R wrist targets on the frozen source clock."""
from pathlib import Path
import hashlib
import json
import sys
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

root=Path.cwd()
out=Path(__file__).resolve().parent
shared=root/'examples/r1_multicontact/runs'
r2=shared/'five-case-review/round2'
ep=root/'examples/egoexplore/ep4/runs/source-small-flask-20261117'
rawfile=ep/'tracking/source_right_wrist_ras_metric.npz'
t=shared/'wbc-20261117/ep4_pose10_confirm/package'
obj=r2/'pair-fix/ep4/pair-fixed'
historical=r2/'divergence-ep4/preserved_stage0_tmp/stage0_trace.npz'
video=root/'examples/file-003.mp4'
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()
def record(p):
    return dict(path=str(p),sha256=digest(p))

old=np.load(historical);tp=np.load(t/'paired_targets.npz'); ob=np.load(obj/'paired_targets.npz'); w=np.load(rawfile)
g=json.loads((t/'geometry.json').read_text());og=json.loads((obj/'geometry.json').read_text()); wm=json.loads((ep/'tracking/source_right_wrist_report.json').read_text())
assert digest(video)==digest(wm['source_video'])
assert g['native_scene_sha256']==og['native_scene_sha256']==digest(g['native_scene_glb'])
assert g['ras_units_per_meter']==og['ras_units_per_meter']==float(w['ras_units_per_meter'])
assert np.array_equal(tp['src_frames'],old['src_frames']) and np.array_equal(tp['src_frames'],ob['src_frames'])
ids=tp['src_frames']
observed=w['valid']&~w['filled']
obs_ids=w['source_frames'][observed]
assert obs_ids.min()<=ids.min() and obs_ids.max()>=ids.min()
is_obs=np.isin(ids,obs_ids)
assert np.array_equal(is_obs,tp['source_wrist_observed']) and is_obs.sum()==248
target=w['T_world_pad_retarget'][observed]
pad=np.repeat(np.eye(4)[None],len(ids),axis=0)
pad[:,:3,3]=np.stack([np.interp(ids,obs_ids,col) for col in target[:,:3,3].T],axis=1)
pad[:,:3,:3]=Slerp(obs_ids,Rotation.from_matrix(target[:,:3,:3]))(np.clip(ids,obs_ids[0],obs_ids[-1])).as_matrix()
pad[is_obs]=target[np.searchsorted(obs_ids,ids[is_obs])]
grip=np.repeat(np.interp(ids,obs_ids,w['grip_retarget'][observed])[:,None],2,axis=1)
assert np.array_equal(pad[is_obs],target[np.searchsorted(obs_ids,ids[is_obs])])
assert np.array_equal(grip[is_obs,0],w['grip_retarget'][observed][np.searchsorted(obs_ids,ids[is_obs])])
oman=json.loads((obj/'source_pair_manifest.json').read_text()); om_frames=oman['observed_object_centroid_source_frames']
# Only carried depth centroids actually consumed in this object's origin track count.
oa=[f for f in om_frames if oman['pick_source_anchor']<f<oman['independently_observed_release_source_frame']]
oa.append(oman['independently_observed_release_source_frame'])
sys.path.insert(0,str(root/'scripts'))
from cb_large_range_sim import rg
yaw=float(Rotation.from_quat(np.asarray(rg.R1_BASE_Q)[[1,2,3,0]]).as_euler('xyz')[2])
base=tp['base_reference_se2'].copy()
base[:,2]+=yaw
source_npz=out/'source_reference.npz'
np.savez_compressed(source_npz,src_frames=ids,T_world_pad_retarget=pad,grip_retarget=grip,T_world_object=ob['T_world_object'],hand_observed=is_obs,object_observed_anchors=np.array(oa),video_fps=tp['video_fps'],grip_states=tp['grip_states'],grip_state_names=old['grip_state_names'])
reg=dict(raw_wrist=record(rawfile),retarget_producer=record(ep/'tracking/retarget_right_wrist_on_ras.py'),raw_source_video=record(Path(wm['source_video'])),source_camera=record(ep/'camera/dense/camera_poses_ras.npz'),metric_registration=record(ep/'camera/support_depth_probe.json'),ras_units_per_meter=float(w['ras_units_per_meter']),native_scene_sha256=g['native_scene_sha256'],object_reference=record(obj/'paired_targets.npz'),object_provenance=record(obj/'source_pair_manifest.json'),r1_template=record(t/'paired_targets.npz'),source_timeline=[int(ids[0]),int(ids[-1])],original_observed_pad_and_grip_exact=int(is_obs.sum()),filled_rows=int((~is_obs).sum()),terminal_hold_rows=int((ids>obs_ids[-1]).sum()),raw_hand='No measured source rows change. Interpolate only missing rows in world XYZ/linear width and Slerp for rotations, between surrounding source observations. After the last observed frame, F827, the terminal 13 unobserved rows carry the last observation without extrapolating motion.',object_evidence='Source-localized mesh placement F530 and measured placement F825. Four independent depth centroids F543/621/699/777, three carry centroids enter the actual object track. Object orientation in carry is inferred from wrist. Mask-depth centroids are not full six-coordinate object pose observations.',true_object_evidence_in_export=oa,archived_stage0=record(historical),archived_pad_equals_legacy_template=bool(np.array_equal(old['T_world_pad'],tp['T_world_pad'])),archived_object_flags=int(old['object_observed'].sum()),object_id=list(g['objects'])[0],base='World XY from original measured static bench and geometry-selected R1 stance. Historical yaw in R1-relative convention; new Stage0 explicitly adds default R1 root yaw for absolute world yaw.',r1_default_yaw_rad=yaw,stage0_base_yaw_convention='world',optimization_audit='No ep4 native AGILE triplet in project or AGILE catalog; other flask episode ep3 has a different source video. Round2 pair-fix/FINDINGS reports zero ep4 AGILE windows.')
(out/'world_registration.json').write_text(json.dumps(reg,indent=2)+'\n')
cfg=dict(video=str(video),retarget=dict(pair_npz=str(source_npz),map=dict(T_world_pad='T_world_pad_retarget',grip='grip_retarget',T_world_object='T_world_object',hand_observed='hand_observed',object_observed_anchors='object_observed_anchors'),object_id=reg['object_id']),base=dict(base_se2=base.tolist()),gravity=dict(note='Registered RAS world in metric units',calibration_reference=str(ep/'camera/support_depth_probe.json')),provenance=str(out/'world_registration.json'),object_mesh=str(t/g['objects'][reg['object_id']]['mesh']),scene=dict(geometry=str(t/'geometry.json'),supports=list(g['supports'])))
(out/'source_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
argv=[sys.executable,str(root/'examples/egoexplore/video_to_r1/run_pipeline.py'),'--out',str(out/'source_freeze'),'--video',str(video),'--config',str(out/'source_config.json'),'--stages','stage0_trace']
subprocess.run(argv,check=True)
trace=out/'source_freeze/stage0/stage0_trace.npz'
stage=np.load(trace)
assert np.array_equal(stage['T_world_pad'][is_obs],pad[is_obs]) and np.array_equal(stage['grip'],grip) and np.array_equal(stage['T_world_object'],ob['T_world_object'])
(out/'agile_windows.json').write_text(json.dumps(dict(windows=[],no_contact_optimization_reason=reg['optimization_audit'],source_video_sha256=digest(video),stage0_sha256=digest(trace),template_pair_sha256=digest(t/'paired_targets.npz'),world_registration_evidence='world_registration.json',world_registration_sha256=digest(out/'world_registration.json'),stage0_base_yaw_convention='world'),indent=2)+'\n')
(out/'inputs.json').write_text(json.dumps(dict(video=str(video),stage0=str(trace),template=str(t),runner_args='--speed .5 --contact-policy'),indent=2)+'\n')
