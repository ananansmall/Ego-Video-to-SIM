import json, shutil, sys
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
repo=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
ex=repo/'examples/456483158-mobile-grasp'
sys.path.insert(0,str(ex/'scene_agile'))
from replay_paired_scene import build_scene, package_sha256, case_collision_mesh, bp, lrt, rg
from finish_456 import arm_info
from replay_paired_scene import torso_pitch_limits
run=ex/'runs/support-transfer-20261117/geometry_ik'
src=run/'baseline'; out=run/'pose_station'
if out.exists(): raise SystemExit(f'refusing to overwrite {out}')
shutil.copytree(src/'package',out/'package')
(out/'ik').mkdir(); (out/'physics').mkdir()
package=out/'package'; planpath=src/'ik/ik_plan.npz'
with np.load(package/'paired_targets.npz') as z: targets={k:z[k].copy() for k in z.files}
with np.load(planpath) as z: plan={k:z[k].copy() for k in z.files}
meta=json.loads((package/'geometry.json').read_text()); finish=meta['finish_456']; supports=meta['supports']; chair=supports['chair']; chair_z=float(chair['center'][2]); yaw_support=float(chair['yaw']); Rchair=Rotation.from_euler('z',yaw_support).as_matrix()[:2,:2]; chair_xy=np.asarray(chair['center'][:2],float); half=np.asarray(chair['half_extents'],float)
mesh_path=case_collision_mesh(package/'case_metric.obj')
mesh=trimesh.load(mesh_path,force='mesh',process=False)
verts=np.asarray(mesh.vertices,float)
box=targets['T_world_object']; n=len(box); gaps=np.empty(n); local=np.empty((n,2))
for i,O in enumerate(box):
 world=verts@O[:3,:3].T+O[:3,3]
 gaps[i]=world[:,2].min()-chair_z
 local[i]=(O[:2,3]-chair_xy)@Rchair
inside=np.all(np.abs(local)<=half+.025,axis=1)
supported_target=(gaps<=.002)&inside
hits=np.flatnonzero(supported_target)
if not len(hits): raise SystemExit('No support-plane contact event in target path')
seat_row=int(hits[0]); seat_source=float(targets['source_time_frames'][seat_row]); finish['seat_frame']=int(targets['src_frames'][seat_row])
finish.setdefault('source_event_frames',{})['seat_frame']=seat_source
meta['support_transfer_event']={'definition':'first target box mesh-bottom gap <= 2 mm while box center is within the chair support footprint plus 25 mm','seat_row':int(seat_row),'seat_source_time_frame':seat_source,'target_mesh_bottom_gap_m':float(gaps[seat_row]),'chair_local_box_center_m':local[seat_row].tolist(),'support_footprint_half_extents_m':half.tolist(),'runtime_release_gate':'unchanged; requires measured chair load and bilateral contact per shared replay runner'}
(package/'geometry.json').write_text(json.dumps(meta,indent=2)+'\n')
# Form an approach station from the measured chair-safe 72-degree held-box fit.
seat=finish['seat']; root_xy=np.asarray(seat['station_base_world_xy'],float); base_delta=root_xy-np.asarray(rg.R1_BASE_P[:2],float)
station_yaw=np.radians(float(seat['base_yaw_deg'])-90.)
source_time=np.asarray(targets['source_time_frames'],float)
keep=np.flatnonzero(source_time<=180.)
if not len(keep): raise SystemExit('missing fixed carry prefix through source time 180')
last=int(keep[-1]); base_old=plan['base_se2'].copy(); q_old=plan['arm_joint_targets'].copy(); base_ref=base_old.copy(); yaw0=float(base_old[last,2]); yaw_delta=(station_yaw-yaw0+np.pi)%(2*np.pi)-np.pi; yaw1=yaw0+yaw_delta
# Use geometric target support gap as the station-arrival phase; keep source-time 180 prefix exact.
gap0=max(float(gaps[last]),.005); gap_end=.005
u=np.clip((gap0-gaps)/(gap0-gap_end),0.,1.); u=u*u*(3.-2.*u)
base_ref[:,0]=base_old[last,0]+u*(base_delta[0]-base_old[last,0]); base_ref[:,1]=base_old[last,1]+u*(base_delta[1]-base_old[last,1]); base_ref[:,2]=yaw0+u*(yaw1-yaw0)
base_ref[:last+1]=base_old[:last+1]
suffix=np.arange(last+1,n)
if len(suffix)==0: raise SystemExit('empty suffix')
scene,robot,_=build_scene(supports)
arm,limits=arm_info(robot)
if not np.array_equal(plan['arm_joint_indices'],arm): raise SystemExit('arm joint map changed')
pitch_limit,pitch_margin=torso_pitch_limits(meta)
target_T=targets['T_world_pad']; target_p=target_T[suffix,:3,3]; target_R=target_T[suffix,:3,:3]
initial=np.r_[base_old[last,:2]-base_ref[suffix[0],:2], yaw0-base_ref[suffix[0],2], q_old[last]]
sol_base,sol_q,pe,oe=lrt.solve_wbc_track(robot,'right',arm,limits,base_ref[suffix,0],base_ref[suffix,1],list(zip(target_p,target_R)),target_p,
 bp.se2_pose,bp._gripper_pad_fk,w_pos=46.,w_ori=5.,w_base=9.,w_yaw=10.,w_posture=.12,w_limit=.65,w_cont=2.,
 n_local=1,n_rand=0,max_nfev=75,base_range=.02,yaw_max=np.deg2rad(5.),ref_yaw=base_ref[suffix,2],
 base_step_max=.025,joint_step_max=6.,q_neutral=q_old[last],torso_pitch=np.deg2rad(pitch_limit-pitch_margin),initial_state=initial)
plan['base_se2'][suffix]=sol_base; plan['arm_joint_targets'][suffix]=sol_q; plan['position_error_mm'][suffix]=pe; plan['orientation_error_deg'][suffix]=oe
plan['base_se2'][:last+1]=base_old[:last+1]; plan['arm_joint_targets'][:last+1]=q_old[:last+1]
plan['position_error_mm'][:last+1]=np.load(planpath)['position_error_mm'][:last+1]; plan['orientation_error_deg'][:last+1]=np.load(planpath)['orientation_error_deg'][:last+1]
plan['package_sha256']=np.array(package_sha256(package))
np.savez_compressed(out/'ik/ik_plan.npz',**plan)
# Hard checks: frozen physical carry plan prefix exact, no route trigger, event from geometry.
with np.load(planpath) as old:
 checks={k:bool(np.array_equal(plan[k][:last+1],old[k][:last+1])) for k in ('base_se2','arm_joint_targets','position_error_mm','orientation_error_deg')}
report={'candidate':'pose_station','fixed_plan_source_time_through':float(source_time[last]),'fixed_prefix_rows':int(last+1),'prefix_exact':checks,
 'seat_event':meta['support_transfer_event'],'target_support_gap_at_prefix_end_mm':float(gaps[last]*1000),
 'base_station_abs_xy_m':root_xy.tolist(),'base_station_world_yaw_deg':float(np.degrees(station_yaw)),
 'base_station_se2_delta':base_delta.tolist(),'base_start_se2':base_old[last].tolist(),'base_end_se2_plan':plan['base_se2'][seat_row].tolist(),
 'support_gap_derived_base_progress_at_source':{str(f):float(u[int(np.argmin(np.abs(source_time-f)))]) for f in (180,190,200,210,220,230)},
 'suffix_IK_p95_mm':float(np.quantile(pe,.95)),'suffix_IK_p95_deg':float(np.quantile(oe,.95)),
 'suffix_IK_max_mm_deg':[float(np.max(pe)),float(np.max(oe))],
 'max_base_step_m':float(np.max(np.linalg.norm(np.diff(plan['base_se2'][last:, :2],axis=0),axis=1))),
 'max_joint_step_deg':float(np.degrees(np.max(np.abs(np.diff(plan['arm_joint_targets'][last:],axis=0))))),
 'no_route_field':'base_reference_se2' not in targets,'package_sha256':str(plan['package_sha256'])}
if not all(checks.values()): raise SystemExit(f'prefix check failed: {checks}')
(out/'build_report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
