#!/usr/bin/env python3
"""Replay frames 0..stop of a package+plan with the same driver as replay_paired_scene
(non-planar base: robot.set_root_pose per substep), dumping per-frame contact pairs
so a failed run's robot-furniture windows can be attributed to a specific link."""
import json
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

EXAMPLE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXAMPLE / "scene_agile"))
sys.path.insert(0, str(EXAMPLE.parents[1] / "scripts"))
from replay_paired_scene import build_scene, make_rigid_body
from cb_large_range_sim import bp, lrt, rg

package = Path(sys.argv[1]).resolve()
ik_plan = Path(sys.argv[2]).resolve()
stop = int(sys.argv[3]) if len(sys.argv) > 3 else 90

targets = np.load(package / "paired_targets.npz")
meta = json.loads((package / "geometry.json").read_text())
supports = meta["supports"]
frames = targets["src_frames"]
fps = float(targets["video_fps"])
plant = np.load(ik_plan)
base, q_plan = plant["base_se2"], plant["arm_joint_targets"]
n = len(frames)
scene, robot, material = build_scene(supports)
joints = robot.get_active_joints()
joint_index = {j.get_name(): i for i, j in enumerate(joints)}
arm = [joint_index[f'right_arm_joint{i+1}'] for i in range(6)] + \
      [joint_index[f'torso_joint{i+1}'] for i in range(4)]
fingers = [joint_index[f'right_gripper_finger_joint{i+1}'] for i in range(2)]
left = [joint_index[f'left_arm_joint{i+1}'] for i in range(6)]
q = robot.get_qpos()
q[left] = rg.R1_LEFT_START
robot.set_qpos(q)
for i, joint in enumerate(joints):
    if i in fingers:
        joint.set_drive_property(stiffness=4000., damping=120., force_limit=28.)
    else:
        joint.set_drive_property(stiffness=2400., damping=150.)
reference = targets["T_world_object"]
case = make_rigid_body(scene, package / "case_metric.obj", reference[0],
                       package / "material_0.png", material)
q[arm], q[fingers] = q_plan[0], targets["grip"][0]
base = base.copy()
base[:, 2] = np.unwrap(base[:, 2])
robot.set_root_pose(bp.se2_pose(*base[0]))
robot.set_qpos(q)
for joint, value in zip(joints, q):
    joint.set_drive_target(float(value))
steps = np.diff(np.floor(np.arange(n + 1) * 250 / fps).astype(int))
robot_links = {link.entity.get_name() for link in robot.get_links()}
support_names = set(supports)
for i in range(min(stop, n)):
    nsteps = steps[i]
    for j, value in zip(arm, q_plan[i]):
        joints[j].set_drive_target(float(value))
    for j, value in zip(fingers, targets["grip"][i]):
        joints[j].set_drive_target(float(value))
    previous = base[max(0, i - 1)]
    delta = base[i] - previous
    pairs = set()
    for sub in range(nsteps):
        robot.set_root_pose(bp.se2_pose(*(previous + delta * (sub + 1) / nsteps)))
        rg.step_sim(scene, robot)
        for contact in scene.get_contacts():
            a, b = (body.get_entity().get_name() for body in contact.bodies)
            imp = sum(np.linalg.norm(point.impulse) for point in contact.points)
            if imp > 1e-6 and ({a, b} & robot_links) and ({a, b} & support_names):
                pairs.add(tuple(sorted((a, b))))
    if pairs:
        print("F%d grip=%.1fmm %s" % (frames[i], targets["grip"][i, 0] * 1000, sorted(pairs)))
print("done")
