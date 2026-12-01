import numpy as np
from pathlib import Path
from replay_paired_scene import build_scene,lrt
s,r,m=build_scene({})
for l in r.links:
    if 'right' in l.name:
        print(l.name, [(type(h).__name__, [k for k in dir(h) if any(t in k for t in ('vert','pose','scale','size','radius','length'))]) for h in l.get_collision_shapes()])
p=Path('finish-full.qHL9Je')
for path in (p/'refined/paired_targets.npz',p/'refined_ik/ik_plan.npz',p/'refined_replay/exec_trace.npz'):
    with np.load(path) as a:
        print(path, [(k,a[k].shape) for k in a.files])
with np.load(p/'refined_ik/ik_plan.npz') as a, np.load(p/'refined_replay/exec_trace.npz') as t, np.load(p/'refined/paired_targets.npz') as g:
    print('fr range / planned pitch / actual / plan error / target-z / actual-z / grip')
    for f in (0,15,35,42,46,48,50,52,54,56,58,60,62,64,66,69,71,73,75,80,87,90,91,92,100,180,244):
        print(f,np.round(np.degrees(lrt.torso_link_pitch(a['arm_joint_targets'][f,6:9])),2),
              np.round(np.degrees(lrt.torso_link_pitch(t['q_actual'][f,t['arm_joint_indices'][6:9]])),2), 
              round(a['position_error_mm'][f],2),round(a['orientation_error_deg'][f],2),round(g['T_world_pad'][f,2,3],4),
              round(t['actual_pad'][f,2,3],4),g['grip'][f].round(3))
