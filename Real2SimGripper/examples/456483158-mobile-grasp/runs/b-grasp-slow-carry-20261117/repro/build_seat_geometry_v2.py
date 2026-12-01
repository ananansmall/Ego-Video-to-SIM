#!/usr/bin/env python3
import hashlib,json,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper'); EX=ROOT/'examples/456483158-mobile-grasp'; RUN=EX/'runs/b-grasp-slow-carry-20261117'
SRC=RUN/'candidate_2x/package'; DST=RUN/'candidate_2x_geometry_v2_prefixsafe/package'; SOLVER=RUN/'seat_solver_B_lock_72deg.json'
if DST.exists(): raise SystemExit(f'Refusing to overwrite {DST}')
shutil.copytree(SRC,DST)
with np.load(SRC/'paired_targets.npz') as z: data={k:z[k].copy() for k in z.files}
original={k:v.copy() for k,v in data.items()}
seat_result=json.loads(SOLVER.read_text()); seat=np.asarray(seat_result['seat_world'],float); lock=np.asarray(seat_result['lock_T_pad_box'],float)
source_time=data['source_time_frames'].astype(float); n=len(source_time)
def smooth(u):
 u=np.clip(u,0.,1.); return u*u*(3.-2.*u)
def pose_interp(p,t):
 p=np.asarray(p,float); lo=np.floor(t).astype(int); hi=np.minimum(lo+1,len(p)-1); a=t-lo; out=np.repeat(np.eye(4)[None],len(t),axis=0)
 for i,(l,h,u) in enumerate(zip(lo,hi,a)):
  out[i,:3,3]=(1-u)*p[l,:3,3]+u*p[h,:3,3]
  if l==h or u<=0: out[i,:3,:3]=p[l,:3,:3]
  elif u>=1: out[i,:3,:3]=p[h,:3,:3]
  else: out[i,:3,:3]=Slerp([0.,1.],Rotation.from_matrix(np.stack((p[l,:3,:3],p[h,:3,:3]))))([u]).as_matrix()[0]
 return out
def pose_blend(a,b,w):
 out=np.empty_like(a)
 for i,u in enumerate(w):
  out[i,:3,3]=(1-u)*a[i,:3,3]+u*b[i,:3,3]
  if u<=0: out[i,:3,:3]=a[i,:3,:3]
  elif u>=1: out[i,:3,:3]=b[i,:3,:3]
  else: out[i,:3,:3]=Slerp([0.,1.],Rotation.from_matrix(np.stack((a[i,:3,:3],b[i,:3,:3]))))([u]).as_matrix()[0]
  out[i,3]=[0.,0.,0.,1.]
 return out
old_box=original['T_world_object']; seat_poses=np.repeat(seat[None],n,axis=0)
w=smooth((source_time-180.)/(222.-180.)); box=pose_blend(old_box,seat_poses,w); box[source_time>=222.]=seat
lock_pad=box@np.linalg.inv(lock)
with np.load(EX/'runs/f75-source-ab-20261117/baseline/frozen/refined_replay/exec_trace.npz') as z: guide_withdraw=pose_interp(z['target_pad'],source_time)
withdraw_w=smooth((source_time-245.)/(255.-245.)); pad=pose_blend(lock_pad,guide_withdraw,withdraw_w)
# Preserve the previously verified B acquisition prefix byte-for-byte.
for key in ('T_world_pad','T_world_object','grip','grip_states','T_pad_object','T_world_gripper','T_gripper_object'):
 if key not in data: continue
 if key=='T_world_pad': data[key]=pad
 elif key=='T_world_object': data[key]=box
 elif key=='T_pad_object': data[key]=np.linalg.inv(pad)@box
 elif key=='T_world_gripper':
  pad_to_gripper=np.linalg.inv(original['T_world_pad'][82])@original['T_world_gripper'][82]
  data[key][82:]=pad[82:]@pad_to_gripper
 elif key=='T_gripper_object': data[key]=np.linalg.inv(data['T_world_gripper'])@box
 data[key][:82]=original[key][:82]
# Keep all post-F82 held-object transforms coherent through the physical release gate.
data['T_pad_object'][82:]=np.linalg.inv(data['T_world_pad'][82:])@data['T_world_object'][82:]
data['T_gripper_object'][82:]=np.linalg.inv(data['T_world_gripper'][82:])@data['T_world_object'][82:]
np.savez_compressed(DST/'paired_targets.npz',**data)
meta=json.loads((DST/'geometry.json').read_text()); finish=meta['finish_456']; finish['seat']=seat_result['best']; finish['seat']['seated_object_world']=seat.tolist(); finish['seat']['pad_world']= (seat@np.linalg.inv(lock)).tolist()
angle=float(np.degrees(Rotation.from_matrix(old_box[np.argmin(abs(source_time-222)),:3,:3].T@seat[:3,:3]).magnitude()))
trans_mm=float(np.linalg.norm(seat[:3,3]-old_box[np.argmin(abs(source_time-222)),:3,3])*1000)
meta['seat_geometry_v2']={'rotation_about_acquired_jaw_axis_deg':72.0,'final_rotation_from_frozen_physical_box_pose_at_source_F222_deg':angle,'final_box_center_offset_from_frozen_physical_box_pose_at_source_F222_mm':trans_mm,'approach_blend_source_frames':[180.0,222.0],'acquired_T_pad_box_locked_from_B_source_F82':lock.tolist(),'source_reference':'frozen passing physical actual_object at original source F222; a simulation path, not an independently measured raw source object pose','seat_clearance_solver':'existing finish_456 seat candidate geometry, extended to the analytic 72 deg jaw-axis tilt; 10.11 mm predicted open-finger clearance; 24/24 station/yaw probes had no robot-chair/table contacts; best station IK diagnostic 7.18 mm and 23.95 deg'}
(DST/'geometry.json').write_text(json.dumps(meta,indent=2)+'\n')
err=np.max(np.abs(data['T_world_pad']@data['T_pad_object']-data['T_world_object']))
assert np.array_equal(data['T_world_pad'][:82],original['T_world_pad'][:82])
assert np.array_equal(data['T_world_object'][:82],original['T_world_object'][:82])
assert np.array_equal(data['grip'][:82],original['grip'][:82])
assert np.array_equal(data['grip_states'][:82],original['grip_states'][:82])
assert err<1e-9
steps=np.linalg.norm(np.diff(data['T_world_pad'][:,:3,3],axis=0),axis=1)*1000
rots=np.degrees(Rotation.from_matrix(data['T_world_pad'][:-1,:3,:3].transpose(0,2,1)@data['T_world_pad'][1:,:3,:3]).magnitude())
assertions={'package':str(DST),'pair_sha256':hashlib.sha256((DST/'paired_targets.npz').read_bytes()).hexdigest(),'geometry_sha256':hashlib.sha256((DST/'geometry.json').read_bytes()).hexdigest(),'rows':n,'source_time_first_last':[float(source_time[0]),float(source_time[-1])],'prefix_exact_rows':[0,81],'transform_identity_max_abs':float(err),'max_pad_step_mm':float(steps.max()),'max_pad_rotation_step_deg':float(rots.max()),'seat_rotation_from_guide_F222_deg':angle,'seat_center_offset_from_guide_F222_mm':trans_mm,'seat_box_world':seat.tolist(),'locked_T_pad_box':lock.tolist(),'geometry_source':'historical passing physical box trace at source F222 with B F82 measured held transform; local 180-222 blend only; no change to support mesh or physics gate'}
(RUN/'candidate_2x_geometry_v2'/'package_assertions.json').write_text(json.dumps(assertions,indent=2)+'\n')
print(json.dumps(assertions,indent=2))
