#!/usr/bin/env python3
"""Replay the frozen exact issued R1 commands; vary only arm interpolation and pad material."""
import json
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[6]
OUT = Path(__file__).resolve().parent
PACKAGE = ROOT / "examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2"
OLD_TRACE = ROOT / "examples/456483158-mobile-grasp/scene_agile/regression-456.3DnRGB/refined_replay/exec_trace.npz"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "examples/r1_multicontact"))
import cb_large_range_sim as sim
import replay_multicontact as mc


def run(label, interpolate_arm, assign_pad_material):
    out = OUT / "corrected-left-fingers" / label
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=False)
    targets = np.load(PACKAGE / "paired_targets.npz", allow_pickle=False)
    meta = json.loads((PACKAGE / "geometry.json").read_text())
    with np.load(OLD_TRACE, allow_pickle=False) as old:
        frames = old["source_frames"].copy()
        base_cmd = old["base_se2_target"].copy()
        arm_cmd = old["arm_joint_targets"].copy()
        finger_cmd = old["finger_joint_targets"].copy()
        steps = old["physics_substeps"].astype(int).copy()
        target_pad = old["target_pad"].copy()
        seed_source_hash = str(old["package_sha256"])
        arm_native = old["arm_joint_indices"].astype(int).copy()
        finger_native = old["finger_joint_indices"].astype(int).copy()
        left_finger_initial_native = old["q_actual"][0, 16:18].copy()
    if not np.array_equal(frames, targets["src_frames"]) or arm_cmd.shape != (300, 10):
        raise ValueError("old issued command trace must match all 300 package frames")

    scene, robot = sim._build_scene(planar_base=True)
    if not np.isclose(scene.get_timestep(), 1/250):
        raise ValueError("expected the shared 250Hz PhysX timestep")
    mat = scene.create_physical_material(1., .9, 0.)
    supports = mc.resolved_supports(PACKAGE, meta["supports"])
    for name, data in supports.items():
        builder = scene.create_actor_builder()
        builder.add_nonconvex_collision_from_file(data["collision_mesh"], material=mat)
        builder.build_static(name=str(name))
    obj_id = "headset_case"
    body = mc.add_object(scene, PACKAGE, obj_id, meta["objects"][obj_id], targets["T_world_object"][0], mat)

    joints = robot.get_active_joints()
    ji = {joint.get_name(): index for index, joint in enumerate(joints)}
    planar = [ji[name] for name in ("planar_joint_x", "planar_joint_y", "planar_joint_yaw")]
    native = [i for i in range(len(joints)) if i not in planar]
    arm = [native[int(x)] for x in arm_native]
    fingers = [native[int(x)] for x in finger_native]
    left_arm = [ji[f"left_arm_joint{i}"] for i in range(1, 7)]
    left_fingers = [ji[f"left_gripper_finger_joint{i}"] for i in (1, 2)]
    q = robot.get_qpos()
    q[left_arm] = sim.rg.R1_LEFT_START
    q[left_fingers] = left_finger_initial_native
    initial_xy = np.asarray(sim.rg.R1_BASE_P)[:2]
    initial_yaw = Rotation.from_quat(np.asarray(sim.rg.R1_BASE_Q)[[1, 2, 3, 0]]).as_euler("xyz")[2]
    base_offset = np.r_[initial_xy, initial_yaw]
    q[planar] = base_cmd[0] + base_offset
    q[arm] = arm_cmd[0]
    q[fingers] = finger_cmd[0]
    robot.set_root_pose(sapien.Pose())
    robot.set_qpos(q)
    for i, joint in enumerate(joints):
        if i in fingers:
            joint.set_drive_property(stiffness=4000., damping=120., force_limit=28.)
        elif i in planar:
            joint.set_drive_property(stiffness=35000., damping=3000., force_limit=5000.)
        else:
            joint.set_drive_property(stiffness=2400., damping=150.)
        joint.set_drive_target(float(q[i]))
    if assign_pad_material:
        for link_name in ("right_gripper_finger_link1", "right_gripper_finger_link2"):
            link = robot.find_link_by_name(link_name)
            for component in link.entity.components:
                for shape in getattr(component, "get_collision_shapes", lambda: ())():
                    shape.set_physical_material(mat)

    finger_links = {"right_gripper_finger_link1", "right_gripper_finger_link2"}
    robot_links = {link.entity.get_name() for link in robot.get_links()}
    pad_link = robot.find_link_by_name("right_gripper_link")
    actual_obj = np.empty((len(frames), 4, 4))
    actual_pad = np.empty_like(actual_obj)
    q_actual = np.empty((len(frames), len(joints)))
    base_actual = np.empty((len(frames), 3))
    bilateral = np.zeros(len(frames), dtype=int)
    support_impulse = {name: np.zeros(len(frames)) for name in supports}
    robot_support = np.zeros(len(frames), dtype=int)
    for i, count in enumerate(steps):
        previous_base = base_cmd[i-1] if i else base_cmd[i]
        previous_arm = arm_cmd[i-1] if i else arm_cmd[i]
        delta_base = base_cmd[i]-previous_base
        if not interpolate_arm:
            for j, value in zip(arm, arm_cmd[i]):
                joints[j].set_drive_target(float(value))
        if i and np.max(finger_cmd[i]) > np.max(finger_cmd[i-1]) + .001:
            for j in fingers:
                joints[j].set_drive_property(stiffness=4000., damping=120., force_limit=12.)
        for j, value in zip(fingers, finger_cmd[i]):
            joints[j].set_drive_target(float(value))
        touched_support = False
        for sub in range(int(count)):
            u = (sub+1)/count
            if interpolate_arm:
                for j, value in zip(arm, previous_arm+(arm_cmd[i]-previous_arm)*u):
                    joints[j].set_drive_target(float(value))
            for j, value, velocity in zip(planar, previous_base+delta_base*u+base_offset, delta_base*250/count):
                joints[j].set_drive_target(float(value))
                joints[j].set_drive_velocity_target(float(velocity))
            sim.rg.step_sim(scene, robot)
            sub_fingers = set()
            for contact in scene.get_contacts():
                a, b = (entity.get_name() for entity in contact.bodies)
                impulse = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
                if impulse <= 1e-6:
                    continue
                if (a in robot_links and b in supports) or (b in robot_links and a in supports):
                    touched_support = True
                if obj_id not in (a, b):
                    continue
                other = b if a == obj_id else a
                if other in finger_links:
                    sub_fingers.add(other)
                if other in support_impulse:
                    support_impulse[other][i] += sum(abs(float(point.impulse[2])) for point in contact.points
                                                       if abs(float(point.normal[2])) > .8)
            if finger_links <= sub_fingers:
                bilateral[i] += 1
        robot_support[i] = int(touched_support)
        actual_obj[i] = body.get_pose().to_transformation_matrix()
        hand = pad_link.entity.get_pose().to_transformation_matrix()
        actual_pad[i] = hand
        actual_pad[i, :3, 3] += hand[:3, 0]*sim.rg.PAD_FWD
        q_actual[i] = robot.get_qpos()
        base_actual[i] = q_actual[i, planar]-base_offset

    bilateral_frames = frames[bilateral > 0]
    target_pair = np.linalg.inv(target_pad) @ targets["T_world_object"]
    actual_pair = np.linalg.inv(actual_pad) @ actual_obj
    wrist_pos = np.linalg.norm(actual_pad[:, :3, 3]-target_pad[:, :3, 3], axis=1)*1000
    wrist_ori = np.degrees(Rotation.from_matrix(actual_pad[:, :3, :3] @ np.transpose(target_pad[:, :3, :3], (0,2,1))).magnitude())
    pair_pos = np.linalg.norm(actual_pair[:, :3, 3]-target_pair[:, :3, 3], axis=1)*1000
    moved = np.flatnonzero(np.linalg.norm(actual_obj[:, :3,3]-actual_obj[0,:3,3],axis=1)>.01)
    chair = support_impulse.get("chair", np.zeros(len(frames)))
    result = {
        "label": label, "source_frames": int(len(frames)), "physics_substeps": int(steps.sum()),
        "simulation_seconds": float(steps.sum()/250), "source_fps": 30.0,
        "input_trace": str(OLD_TRACE), "input_trace_package_sha256": seed_source_hash,
        "arm_interpolation": "common_substep_linear" if interpolate_arm else "old_frame_hold",
        "explicit_old_pad_physical_material": bool(assign_pad_material),
        "object_mesh_sha256": meta["objects"][obj_id]["mesh_sha256"],
        "bilateral_frames": int(len(bilateral_frames)),
        "bilateral_source_frame_first": int(bilateral_frames[0]) if len(bilateral_frames) else None,
        "bilateral_substeps_total": int(bilateral.sum()),
        "object_first_10mm_move_frame": int(frames[moved[0]]) if len(moved) else None,
        "chair_contact_frames": frames[np.flatnonzero(chair>1e-6)].tolist(),
        "chair_vertical_impulse_sum_ns": float(chair.sum()),
        "robot_support_contact_frames": frames[np.flatnonzero(robot_support)].tolist(),
        "right_wrist_target_p95_mm": float(np.quantile(wrist_pos,.95)),
        "right_wrist_target_p95_deg": float(np.quantile(wrist_ori,.95)),
        "pad_object_translation_error_p95_mm": float(np.quantile(pair_pos,.95)),
        "max_pair_translation_error_mm": float(pair_pos.max()),
        "final_15_frame_object_drift_mm": float(np.max(np.linalg.norm(actual_obj[-15:,:3,3]-actual_obj[-1,:3,3],axis=1))*1000),
        "actual_vs_commanded_arm_max_deg": float(np.degrees(np.max(np.abs(q_actual[:,arm]-arm_cmd)))),
        "base_xy_actual_vs_commanded_p95_mm": float(np.quantile(np.linalg.norm(base_actual[:,:2]-base_cmd[:,:2],axis=1),.95)*1000),
        "release_authorization": "not modeled; this is execution-only, no controller or support-gate claim"
    }
    np.savez_compressed(out/"trace.npz", source_frames=frames, physics_substeps=steps,
        target_base_se2=base_cmd, actual_base_se2=base_actual,
        target_arm_joint_positions=arm_cmd, target_finger_joint_positions=finger_cmd,
        q_actual=q_actual, target_pad=target_pad, actual_pad=actual_pad,
        target_object=targets["T_world_object"], actual_object=actual_obj,
        bilateral_substeps=bilateral,
        support_names=np.asarray(list(support_impulse)),
        support_vertical_impulse_by_name=np.asarray([support_impulse[k] for k in support_impulse]),
        robot_support_collision_frames=robot_support)
    (out/"result.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def main():
    cases = [("old_hold_old_pad_material", False, True),
             ("old_hold_default_pad_material", False, False),
             ("common_interp_old_pad_material", True, True),
             ("common_interp_default_pad_material", True, False)]
    results = [run(*case) for case in cases]
    (OUT/"corrected-left-fingers"/"summary.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
