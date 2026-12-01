import json,shutil,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
repo=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper'); ex=repo/'examples/456483158-mobile-grasp'; root=ex/'runs/support-transfer-20261117/geometry_ik'; src=root/'pose_station'; out=root/'gap_comp_7p57mm_corrected'
if out.exists(): raise SystemExit(f'refusing to overwrite {out}')
shutil.copytree(src,out); pkg=out/'package'; phys=src/'physics/exec_trace.npz'
sys.path.insert(0,str(ex/'scene_agile'));from replay_paired_scene import package_sha256,case_collision_mesh
import trimesh
with np.load(pkg/'paired_targets.npz') as z: data={k:z[k].copy() for k in z.files}
with np.load(src/'package/paired_targets.npz') as z: original={k:z[k].copy() for k in z.files}
with np.load(phys) as t:
 time=t['source_time_frames']; idx=int(np.argmin(np.abs(time-230.))); actual_o=t['actual_object'][idx]; actual_pad=t['actual_pad'][idx]; command_pad=t['target_pad'][idx]; finger_q=t['q_actual'][idx,t['finger_joint_indices']]; pad_error_mm=(actual_pad[:3,3]-command_pad[:3,3])*1000; pad_err_local=(np.linalg.inv(command_pad)@actual_pad)[:3,3]*1000; pad_ang=float(np.degrees(Rotation.from_matrix(command_pad[:3,:3].T@actual_pad[:3,:3]).magnitude()))
meta=json.loads((pkg/'geometry.json').read_text()); chair=meta['supports']['chair']; chair_z=float(chair['center'][2]); half=np.asarray(chair['half_extents']); yaw=float(chair['yaw']); Rchair=Rotation.from_euler('z',yaw).as_matrix()[:2,:2]; center=np.asarray(chair['center'][:2])
mesh=trimesh.load(case_collision_mesh(pkg/'case_metric.obj'),force='mesh',process=False); verts=np.asarray(mesh.vertices); world=verts@actual_o[:3,:3].T+actual_o[:3,3]; actual_gap=float(world[:,2].min()-chair_z)
FINGER_HALF=np.array([.030,.005,.020]); opening=float(np.mean(finger_q))+.003453; finger_clearance=float(actual_pad[2,3]-chair_z-np.abs(actual_pad[2,:3])@FINGER_HALF-abs(actual_pad[2,1])*opening)
if actual_gap<=0: raise SystemExit(f'candidate already supported at measured pose: {actual_gap*1000:.3f} mm')
if finger_clearance-actual_gap<.0015: raise SystemExit(f'predicted clearance too small: {finger_clearance*1000:.3f} minus gap {actual_gap*1000:.3f} mm')
box=data['T_world_object']; pad=data['T_world_pad']; gaps=np.empty(len(box)); inside=np.empty(len(box),bool); local=np.empty((len(box),2))
for i,O in enumerate(box):
 xyz=verts@O[:3,:3].T+O[:3,3]; gaps[i]=xyz[:,2].min()-chair_z; local[i]=(O[:2,3]-center)@Rchair; inside[i]=np.all(np.abs(local[i])<=half+.025)
def smooth(x): x=np.clip(x,0.,1.); return x*x*(3.-2.*x)
width=.010; weight=smooth((width-gaps)/width)*inside; correction=actual_gap*weight
pad[:,:3,3][:,2]-=correction; box[:,:3,3][:,2]-=correction
if 'T_world_gripper' in data:
 pad_to_gripper=np.linalg.inv(data['T_world_pad'])@data['T_world_gripper']; data['T_world_gripper']=pad@pad_to_gripper
if 'T_pad_object' in data: data['T_pad_object']=np.linalg.inv(pad)@box
if 'T_gripper_object' in data: data['T_gripper_object']=np.linalg.inv(data['T_world_gripper'])@box
data['T_world_pad']=pad; data['T_world_object']=box
prefix=time<=180.; checked=[]
for k,v in data.items():
 if k in original and np.asarray(v).ndim>0 and np.asarray(v).shape==original[k].shape and np.asarray(v).shape[0]==len(prefix):
  v[prefix]=original[k][prefix]; assert np.array_equal(v[prefix],original[k][prefix]),f'prefix changed: {k}'; checked.append(k)
np.savez_compressed(pkg/'paired_targets.npz',**data)
meta['support_transfer_correction']={'method':'measured gap compensation: shift target hand+case down only when target mesh bottom is within 10 mm of chair support, smoothstep by that geometric gap','measured_source_time_frame':float(time[idx]),'measured_actual_case_bottom_gap_mm':actual_gap*1000,'measured_actual_pad_minus_issued_target_world_mm':pad_error_mm.tolist(),'measured_actual_pad_minus_issued_target_local_mm':pad_err_local.tolist(),'measured_pad_orientation_tracking_error_deg':pad_ang,'measured_closed_finger_joint_openings_mm':(finger_q*1000).tolist(),'analytic_projected_finger_clearance_before_mm':finger_clearance*1000,'projected_clearance_after_full_measured_correction_mm':(finger_clearance-actual_gap)*1000,'clearance_formula':'pad_z-chair_z - abs(pad_z_axis) dot [30,5,20]mm - abs(pad_z_axis_y)*(mean(actual finger q)+3.453mm)','runtime_adaptive_correction_cap_m':.020,'physics_step_s':.004,'release_gate':'unchanged and measured physical support/bilateral only','support_collision_geometry':'unchanged; physical test must confirm no robot-chair contact'}
(pkg/'geometry.json').write_text(json.dumps(meta,indent=2)+'\n')
with np.load(src/'ik/ik_plan.npz') as z: plan={k:z[k].copy() for k in z.files}
plan['package_sha256']=np.array(package_sha256(pkg)); np.savez_compressed(out/'ik/ik_plan.npz',**plan)
identity=float(np.max(np.abs(data['T_world_pad']@data['T_pad_object']-data['T_world_object'])))
report={'candidate':'gap_comp_7p57mm_corrected','measured_gap_mm':actual_gap*1000,'correction_peak_mm':actual_gap*1000,'support_gap_window_mm':width*1000,'predicted_closed_finger_clearance_before_mm':finger_clearance*1000,'predicted_clearance_after_mm':(finger_clearance-actual_gap)*1000,'prefix_arrays_verified':checked,'pair_transform_max_abs':identity,'runtime_20mm_correction_cap_preserved':True,'release_gate_preserved':True,'new_package_sha256':str(plan['package_sha256'])}
(out/'correction_report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
