#!/usr/bin/env python3
"""Independent read-only comparison of current large_range_track WBC on bp14."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[5]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'))
import bp14_dual_arm_sim as bp
import large_range_track as lrt
import robotwin_r1_duck_grasp as rg
z=np.load(OUT/'bp14_dual_targets.npz')
base0=np.asarray(z['base_reference_se2'],float)
TL=np.asarray(z['T_world_pad_left'],float); TR=np.asarray(z['T_world_pad_right'],float)
pL,RL=TL[:,:3,3],TL[:,:3,:3]; pR,RR=TR[:,:3,3],TR[:,:3,:3]
tgtL=list(zip(pL,RL)); tgtR=list(zip(pR,RR))
scene,robot=bp.build_scene_and_robot()
joints=robot.get_active_joints(); idx={j.get_name():i for i,j in enumerate(joints)}
L=[idx[f'left_arm_joint{i}'] for i in range(1,7)]
R=[idx[f'right_arm_joint{i}'] for i in range(1,7)]
T=[idx[f'torso_joint{i}'] for i in range(1,5)]
sel=R+T+L
lim=np.vstack([bp._limits('right'), np.array([joints[i].get_limits()[0] for i in T]), bp._limits('left')])
q=robot.get_qpos().copy()
rawL=np.asarray(z['left_arm'],float); rawR=np.asarray(z['right_arm'],float)
q0=np.r_[np.clip(rawR[0],bp._limits('right')[:,0],bp._limits('right')[:,1]),
         np.zeros(4),np.clip(rawL[0],bp._limits('left')[:,0],bp._limits('left')[:,1])]
q[sel]=q0; robot.set_qpos(q); initial=np.r_[0.,0.,0.,q0]; qneutral=q0.copy()
args=dict(w_pos=42.,w_ori=4.,w_base=3.,w_yaw=.8,w_bcont=4.,w_cont=1.5,
    acceleration_weight=.5,base_range=.35,yaw_max=.5,use_yaw=True,n_local=1,n_rand=0,
    base_step_max=.025,joint_step_max=10.,max_nfev=70,diff_step=1e-4,
    optimize_continuity=True,yaw_step_max=3.,torso_pitch=np.radians([9.,11.,13.]),
    q_neutral=qneutral)
def solve(primary,secondary,frames,targets,positions,ref,initial_seed,seed=0):
    st=time.perf_counter()
    result=lrt.solve_wbc_track(robot,primary,sel,lim,ref[:,0],ref[:,1],targets,positions,
       bp.se2_pose,bp._gripper_pad_fk,secondary_tgt=secondary,initial_seed=initial_seed,seed=seed,**args)
    sec=time.perf_counter()-st
    base,sol,pe,oe=result
    return base,sol,sec

def err_side(side,sel_side,base,sol,targets):
    ep=[]; er=[]
    for k in range(len(sol)):
        robot.set_root_pose(bp.se2_pose(base[k,0],base[k,1],base[k,2]))
        p,Rm=bp._gripper_pad_fk(robot,side,sel,sol[k])
        p0,R0=targets[k]
        ep.append(float(np.linalg.norm(p-p0)*1000.))
        er.append(float(np.degrees(np.arccos(np.clip((np.trace(R0.T@Rm)-1.)/2.,-1.,1.)))))
    return np.asarray(ep),np.asarray(er)
def stats(x): return {'median':float(np.median(x)),'p95':float(np.percentile(x,95)),'max':float(np.max(x))}
def motion(base,sol):
    db=np.diff(base[:,:2],axis=0); dy=np.diff(base[:,2]); dq=np.diff(sol,axis=0)
    jerk=np.diff(sol,n=3,axis=0)
    return {'max_base_step_m':float(np.linalg.norm(db,axis=1).max()) if len(db) else 0.,
      'max_yaw_step_deg':float(np.degrees(np.abs(dy)).max()) if len(dy) else 0.,
      'max_joint_step_deg':float(np.degrees(np.abs(dq)).max()) if len(dq) else 0.,
      'rms_joint_jerk_deg_frame3':float(np.degrees(np.sqrt(np.mean(jerk**2)))) if len(jerk) else 0.,
      'base_displacement_max_m':float(np.linalg.norm(base[:,:2],axis=1).max()),
      'torso_joint1_3_peak_deg':np.degrees(np.max(np.abs(sol[:,6:9]),axis=0)).tolist(),
      'torso_joint4_peak_deg':float(np.degrees(np.abs(sol[:,9]).max()))}
# Full dual-target solve. The secondary is the opposite hand per frame, never a made-up mask.
N=len(pL); secL=list(zip(pL,RL))
baseD,qD,tD=solve('right',secL,np.arange(N),tgtR,pR,base0,initial)
epRD,erRD=err_side('right',R,baseD,qD,tgtR); epLD,erLD=err_side('left',L,baseD,qD,tgtL)
# Primary-only control uses the same target rows but no secondary objectives.
baseP,qP,tP=solve('right',None,np.arange(N),tgtR,pR,base0,initial,seed=0)
epRP,erRP=err_side('right',R,baseP,qP,tgtR); epLP,erLP=err_side('left',L,baseP,qP,tgtL)
# API control: explicit omitted-secondary interval; this is not claimed as a bp14 validity mask.
a,b=36,N
subframes=np.arange(a,b); subsec=[None]*len(subframes)
subbase,subq,subt=solve('right',subsec,subframes,tgtR[a:b],pR[a:b],base0[a:b],initial,seed=1)
sub_eR,sub_oR=err_side('right',R,subbase,subq,tgtR[a:b]); sub_eL,sub_oL=err_side('left',L,subbase,subq,tgtL[a:b])
np.savez_compressed(OUT/'wbc_dual_source_seed_wbase3.npz',source_frame=np.arange(N),base_se2=baseD,joint_solution=qD,
    pos_err_left_mm=epLD,ori_err_left_deg=erLD,pos_err_right_mm=epRD,ori_err_right_deg=erRD,
    primary_only_base_se2=baseP,primary_only_joint_solution=qP,
    primary_only_pos_err_left_mm=epLP,primary_only_ori_err_left_deg=erLP,
    primary_only_pos_err_right_mm=epRP,primary_only_ori_err_right_deg=erRP,
    none_control_source_frame=subframes,none_control_base_se2=subbase,none_control_joint_solution=subq)
result={'source_frames':N,'left_and_right_targets_present_all_rows':True,
 'source_inactive_mask':None,
 'none_control':{'rows':[a,b-1],'secondary_target':None,'purpose':'API missing-target control only; not a source-derived inactive interval','runtime_s':subt,
    'primary_right_position_error_mm':stats(sub_eR),'primary_right_orientation_error_deg':stats(sub_oR)},
 'dual_target_wbc':{'runtime_s':tD,'left_position_error_mm':stats(epLD),'left_orientation_error_deg':stats(erLD),
    'right_position_error_mm':stats(epRD),'right_orientation_error_deg':stats(erRD),**motion(baseD,qD)},
 'primary_only_control':{'runtime_s':tP,'right_position_error_mm':stats(epRP),'right_orientation_error_deg':stats(erRP),
    'left_position_error_mm':stats(epLP),'left_orientation_error_deg':stats(erLP),**motion(baseP,qP)},
 'secondary_target_influence':{'max_base_translation_change_m':float(np.linalg.norm(baseD[:,:2]-baseP[:,:2],axis=1).max()),
    'max_base_yaw_change_deg':float(np.degrees(np.abs(baseD[:,2]-baseP[:,2]).max())),
    'max_torso_joint_change_deg':float(np.degrees(np.abs(qD[:,6:10]-qP[:,6:10]).max()))}}
(OUT/'wbc_source_seed_wbase3_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
