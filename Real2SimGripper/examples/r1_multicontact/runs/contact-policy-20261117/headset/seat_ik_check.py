import sys
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent
sys.path.insert(0,str(r.parents[2]))
from replay_multicontact import _build_scene,bp,lrt
a=np.load(r/"physics-contact-seek/multicontact_trace.npz")
scene,robot=_build_scene()
js=robot.get_active_joints()
names={j.get_name():i for i,j in enumerate(js)}
ix=[names[f"right_arm_joint{i+1}"] for i in range(6)]+[names[f"torso_joint{i+1}"] for i in range(4)]
bounds=np.vstack((bp._limits("right"), [js[j].get_limits()[0] for j in ix[6:]]))
for row in [218,219,220]:
 q=a["arm_joint_targets"][row]
 qr=robot.get_qpos()
 qr[ix]=q
 robot.set_root_pose(bp.se2_pose(*a["base_se2_target"][row]))
 robot.set_qpos(qr)
 for n in (6,10):
  p,R=bp._gripper_pad_fk(robot,"right",ix[:n],q[:n])
  target=p-[0.,0.,.0006]
  lo=np.maximum(bounds[:n,0],q[:n]-np.deg2rad(2))
  hi=np.minimum(bounds[:n,1],q[:n]+np.deg2rad(2))
  ans=bp.limit_aware_resolve(robot,"right",ix[:n],q[:n],lo,hi,w_pos=42.,w_ori=10.,target=(target,R))
  P,_=bp._gripper_pad_fk(robot,"right",ix[:n],ans)
  print(row,n,"p",p,"actual dmm",1e3*(P-p),"remaining",np.linalg.norm(P-target)*1000,"dq",np.max(np.abs(ans-q[:n])),"torso",lrt.torso_link_pitch(ans[6:9])*180/np.pi if n==10 else None)
