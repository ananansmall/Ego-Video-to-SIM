#!/usr/bin/env python3
"""Probe which robot links touch the table during F54-62 of a given plan (native rig)."""
import json, sys
from pathlib import Path
import numpy as np
import sapien.core as sapien

PACK=Path('scene_agile/template-456.f9JUrt/refined')
PLAN=Path(sys.argv[1])
sys.path.insert(0,'scene_agile'); sys.path.insert(0,'../../scripts')
from replay_paired_scene import build_scene, make_rigid_body
from cb_large_range_sim import bp, rg
from scipy.spatial.transform import Rotation

targets=np.load(PACK/'paired_targets.npz')
meta=json.loads((PACK/'geometry.json').read_text())
supports=meta['supports']
frames=targets['src_frames']; fps=float(targets['video_fps'])
plant=np.load(PLAN); base,qplan=plant['base_se2'],plant['arm_joint_targets']
n=len(frames)
scene,robot,material=build_scene(supports)
joints=robot.get_active_joints(); ji={j.get_name():i for i,j in enumerate(joints)}
arm=[ji[f'right_arm_joint{i+1}'] for i in range(6)]+[ji[f'torso_joint{i+1}'] for i in range(4)]
fingers=[ji[f'right_gripper_finger_joint{i+1}'] for i in range(2)]
left=[ji[f'left_arm_joint{i+1}'] for i in range(6)]
q=robot.get_qpos(); q[left]=rg.R1_LEFT_START; robot.set_qpos(q)
for i,joint in enumerate(joints):
    if i in fingers: joint.set_drive_property(stiffness=4000.,damping=120.,force_limit=28.)
    else: joint.set_drive_property(stiffness=2400.,damping=150.)
case=make_rigid_body(scene,PACK/'case_metric.obj',targets['T_world_object'][0],PACK/'material_0.png',material)
q[arm],q[fingers]=qplan[0],targets['grip'][0]
base=base.copy(); base[:,2]=np.unwrap(base[:,2])
robot.set_root_pose(bp.se2_pose(*base[0])); robot.set_qpos(q)
for j,val in zip(joints,q): j.set_drive_target(float(val))
steps=np.diff(np.floor(np.arange(n+1)*250/fps).astype(int))
robot_links={l.entity.get_name() for l in robot.get_links()}
supports_names=set(supports)
for i in range(min(66,n)):
    for j,val in zip(arm,qplan[i]): joints[j].set_drive_target(float(val))
    for j,val in zip(fingers,targets['grip'][i]): joints[j].set_drive_target(float(val))
    prev=base[max(0,i-1)]; delta=base[i]-prev
    pairs=set()
    for sub in range(steps[i]):
        robot.set_root_pose(bp.se2_pose(*(prev+delta*(sub+1)/steps[i])))
        rg.step_sim(scene,robot)
        for c in scene.get_contacts():
            a,b=(body.get_entity().get_name() for body in c.bodies)
            imp=sum(np.linalg.norm(p.impulse) for p in c.points)
            if imp>1e-6 and ({a,b}&robot_links) and ({a,b}&supports_names):
                pairs.add(tuple(sorted((a,b))))
    if pairs:
        print('F%d grip=%.1fmm %s'%(frames[i],targets['grip'][i,0]*1000,sorted(pairs)))
print('done')
