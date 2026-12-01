import numpy as np
from replay_paired_scene import lrt, bp
p='finish-full.qHL9Je/'
with np.load(p+'refined_replay/exec_trace.npz') as t, np.load(p+'refined_ik/ik_plan.npz') as a:
    q=t['q_actual'][:,t['arm_joint_indices'][6:9]]
    deg=np.degrees(lrt.torso_link_pitch(q))
    for i in np.flatnonzero((np.abs(deg)>[11.5,15.5,17.5]).any(1)):
        print(i,'measured',deg[i].round(3),'target',np.degrees(lrt.torso_link_pitch(a['arm_joint_targets'][i,6:9])).round(3),'vel',np.degrees(np.diff(q,axis=0)[i-1]).round(2))
    print('peaks',np.argmax(abs(deg),axis=0))
