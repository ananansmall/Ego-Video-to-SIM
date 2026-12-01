#!/usr/bin/env python3
"""Build source-linked dual pad targets and the legacy fixed-base IK baseline."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT/'scripts'))
import bp14_dual_arm_sim as bp
import robotwin_r1_duck_grasp as rg
OUT=Path(__file__).resolve().parent
qL=np.load(Path(bp.QPOS_DIR)/'hawor_r1_dual_tracking_left.npy')
qR=np.load(Path(bp.QPOS_DIR)/'hawor_r1_dual_tracking_right.npy')
N=min(len(qL),len(qR))
mL,nL=bp._pick_convention(qL[:N,:6],'left')
mR,nR=bp._pick_convention(qR[:N,:6],'right')
rawL=rg.smooth_traj(qL[:N,:6]*mL,5,2)
rawR=rg.smooth_traj(qR[:N,:6]*mR,5,2)
scene,robot=bp.build_scene_and_robot()
js=robot.get_active_joints(); jidx={j.get_name():i for i,j in enumerate(js)}
L=[jidx[f'left_arm_joint{i}'] for i in range(1,7)]
R=[jidx[f'right_arm_joint{i}'] for i in range(1,7)]
limL=bp._limits('left'); limR=bp._limits('right')
tgtL=[]; tgtR=[]
# The target poses come from the actual existing retarget tracks at the source base.
for k in range(N):
    tgtL.append(bp._gripper_pad_fk(robot,'left',L,rawL[k]))
    tgtR.append(bp._gripper_pad_fk(robot,'right',R,rawR[k]))
pL=np.array([x[0] for x in tgtL]); RL=np.array([x[1] for x in tgtL])
pR=np.array([x[0] for x in tgtR]); RR=np.array([x[1] for x in tgtR])
def mats(p,Rs):
    T=np.repeat(np.eye(4)[None],N,axis=0); T[:,:3,:3]=Rs; T[:,:3,3]=p; return T
TL=mats(pL,RL); TR=mats(pR,RR)
np.savez_compressed(OUT/'bp14_dual_targets.npz', source_frame=np.arange(N),
    left_raw=qL[:N],right_raw=qR[:N],left_arm=rawL,right_arm=rawR,
    T_world_pad_left=TL,T_world_pad_right=TR,base_reference_se2=np.zeros((N,3)),
    grip_left=qL[:N,6:8],grip_right=qR[:N,6:8])
# Legacy baseline: fixed base, sequential warm-seeded separate per-arm IK.
base_pose=bp.se2_pose(0.,0.,0.)
robot.set_root_pose(base_pose)
solL=[]; solR=[]; seedL=seedR=None
start=time.perf_counter()
for k in range(N):
    a=bp.limit_aware_resolve(robot,'left',L,rawL[k],limL[:,0],limL[:,1],target=tgtL[k],seed=seedL)
    b=bp.limit_aware_resolve(robot,'right',R,rawR[k],limR[:,0],limR[:,1],target=tgtR[k],seed=seedR)
    solL.append(a); solR.append(b); seedL=a; seedR=b
baseline_seconds=time.perf_counter()-start
solL=np.array(solL); solR=np.array(solR)
def residuals(side,sel,sol,targets):
    ep=[]; er=[]
    for k,q in enumerate(sol):
        p,Rm=bp._gripper_pad_fk(robot,side,sel,q)
        p0,R0=targets[k]
        ep.append(np.linalg.norm(p-p0))
        er.append(np.degrees(np.arccos(np.clip((np.trace(R0.T@Rm)-1)/2,-1,1))))
    return np.array(ep),np.array(er)
epL,erL=residuals('left',L,solL,tgtL); epR,erR=residuals('right',R,solR,tgtR)
def smoothmetrics(q):
    dq=np.diff(q,axis=0); jerk=np.diff(q,n=3,axis=0)
    return {'max_dq_deg':float(np.degrees(np.abs(dq).max())),
            'rms_jerk_deg_frame3':float(np.degrees(np.sqrt(np.mean(jerk**2))))}
np.savez_compressed(OUT/'fixed_base_baseline.npz', source_frame=np.arange(N),
    q_left=solL,q_right=solR,pos_err_left_m=epL,ori_err_left_deg=erL,
    pos_err_right_m=epR,ori_err_right_deg=erR)
def stats(x): return {'median':float(np.median(x)),'p95':float(np.percentile(x,95)),'max':float(np.max(x))}
report={'source':'/cto_studio/linzhengan/3d_ws/_scratch/bp14/render/tracking/hawor_r1_dual_tracking_{left,right}.npy',
 'frames':N,'source_mask':None,'inactive_interval_claim':'none; both source arrays are dense and finite',
 'convention':{'left':nL,'right':nR},'target_base':'original R1 base, zero SE2 offsets',
 'targets':'world pad pose from bp14_dual_arm_sim._gripper_pad_fk after existing smooth_traj preprocessing',
 'fixed_base_separate_IK_seconds':baseline_seconds,
 'fixed_base':{'left':{**{'position_error_m':stats(epL),'orientation_error_deg':stats(erL)},**smoothmetrics(solL)},
               'right':{**{'position_error_m':stats(epR),'orientation_error_deg':stats(erR)},**smoothmetrics(solR)}}}
(OUT/'baseline_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
