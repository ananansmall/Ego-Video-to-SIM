import json
import numpy as np
from pathlib import Path
import sys
from repair_scene_ik import clearance,collision_points,support_box
from replay_paired_scene import bp,build_scene
pkg=Path('finish-full.qHL9Je/refined')
supports=json.loads((pkg/'geometry.json').read_text())['supports']
s,r,m=build_scene(supports)
points=collision_points(r)
boxes=[support_box(supports['table'])]
for name in sys.argv[1:]:
    with np.load(Path(name)/'exec_trace.npz') as t:
        print(name)
        for f in range(46,68):
            a=t['q_actual'][f]
            r.set_root_pose(bp.se2_pose(*t['base_se2'][f])); r.set_qpos(a)
            ds=clearance(points,boxes)
            r.set_root_pose(bp.se2_pose(*t['base_se2_target'][f]))
            a[t['arm_joint_indices']]=t['arm_joint_targets'][f]
            a[t['finger_joint_indices']]=t['finger_joint_targets'][f]
            r.set_qpos(a)
            dt=clearance(points,boxes)
            print(f,'actual', (ds*1000).round(1),'target',(dt*1000).round(1),'box',t['actual_object'][f,:3,3].round(4))
