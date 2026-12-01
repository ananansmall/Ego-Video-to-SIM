#!/usr/bin/env python3
"""Isolated full-R1 file-015 contact-gated close and lift comparison."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import sapien.core as sapien
import trimesh
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO_ROOT = next(p for p in (HERE, *HERE.parents)
                 if (p / "examples/egoexplore/ep16/stage0-replay").is_dir())
WORKSPACE_ROOT = REPO_ROOT.parent
STAGE = REPO_ROOT / "examples/egoexplore/ep16/stage0-replay"
URDF = WORKSPACE_ROOT / "Ego-Video-to-SIM/libs/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf"
MASS = 0.08
DT = 1 / 250
PAD_FWD = 0.0369
PAD_LIFT_M = 0.05
FRICTION_COEFFICIENT = 0.5
GRAVITY_FORCE_MARGIN = 1.2
MIN_NORMAL_FORCE_N = MASS * 9.81 / (2.0 * FRICTION_COEFFICIENT) * GRAVITY_FORCE_MARGIN
MAX_NORMAL_FORCE_N = 3.0
CONTACT_STABLE_TICKS = 20
CLOSE_TIMEOUT_TICKS = 500
NOMINAL_CLOSE_RATE_M_S = 0.05
FORCE_FEEDBACK_RATE_M_S = 0.006
FORCE_FEEDBACK_MAX_EXTRA_M = 0.003
NOMINAL_FORCE_HOLD_TICKS = 200
GRASP_HOLD_TICKS = 50
CONTACT_LOSS_TICKS = 3
VELOCITY_SETTLE_TICKS = 10
VELOCITY_SETTLE_TIMEOUT_TICKS = 100
VELOCITY_SETTLE_RAD_S = 0.01
FINAL_HOLD_TICKS = 200
SUPPORT_ACTOR = "file015_diagnostic_stand"
SUPPORT_GEOMETRY_KNOWN = False
MAX_BOTTLE_TARGET_ERROR_M = 0.005
MAX_FINAL_RELATIVE_SLIP_M = 0.003
MAX_SUSTAINED_SLIP_TICKS = 10
INITIAL_FINGER_OPENING_M = 0.045
CONTROL_THRESHOLD_EPS = 1e-9


def find_repo(start):
    for p in (start, *start.parents):
        if (p / "examples/egoexplore/ep16/stage0-replay").is_dir():
            return p
    raise FileNotFoundError("cannot infer Real2SimGripper repository root")


def inputs(input_dir):
    with np.load(input_dir / "D_geometry_contact_target.npz", allow_pickle=False) as z:
        frames = z["src_frames"].astype(int).tolist()
        trace = {k: z[k] for k in z.files}
    warm = {int(r["source_frame"]): r
            for r in csv.DictReader((input_dir / "warm_geometry_joints.csv").open())}
    with np.load(input_dir / "hull_opening.npz", allow_pickle=False) as z:
        hf = z["source_frames"].astype(int)
        grip = z["grip"].astype(float)
    openings = {int(f): grip[i] for i, f in enumerate(hf)}
    if 4326 not in frames or 4326 not in warm or 4326 not in openings:
        raise ValueError("F4326 D pose, warm joints, and hull opening must align")
    return trace, warm, openings


def pose_from_matrix(T):
    q = Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]
    return sapien.Pose(p=T[:3, 3], q=q)


def bottle_vertices_world(T, mesh):
    return mesh.vertices @ T[:3, :3].T + T[:3, 3]


def add_stand(scene, mesh, T, gap=0.001):
    v = bottle_vertices_world(T, mesh)
    lo, hi = v.min(0), v.max(0)
    top = float(lo[2] - gap)
    b = scene.create_actor_builder()
    mat = scene.create_physical_material(0.5, 0.5, 0.0)
    b.set_physx_body_type("static")
    b.add_box_collision(half_size=[max(0.07, (hi[0] - lo[0]) / 2 + 0.04),
                                   max(0.07, (hi[1] - lo[1]) / 2 + 0.04),
                                   0.01], material=mat)
    actor = b.build(name=SUPPORT_ACTOR)
    actor.set_pose(sapien.Pose(p=[float((lo[0] + hi[0]) / 2),
                                  float((lo[1] + hi[1]) / 2), top - 0.01]))
    return actor, top


def add_bottle(scene, hull, T):
    mat = scene.create_physical_material(0.5, 0.5, 0.0)
    b = scene.create_actor_builder()
    b.set_physx_body_type("dynamic")
    b.add_convex_collision_from_file(str(hull), material=mat)
    actor = b.build(name="file015_bottle")
    actor.set_pose(pose_from_matrix(T))
    comp = next(c for c in actor.get_components() if hasattr(c, "get_linear_velocity"))
    comp.mass = MASS
    return actor


def normal_contact_snapshot(scene):
    finger_names = ("right_gripper_finger_link1", "right_gripper_finger_link2")
    forces = {name: 0.0 for name in finger_names}
    support_force_by_actor = {}
    bottle_rows = []
    robot_stand_rows = []
    for contact in scene.get_contacts():
        bodies = [b.get_entity().get_name() for b in contact.bodies]
        if "file015_bottle" not in bodies and SUPPORT_ACTOR in bodies:
            impulse_n = 0.0
            penetration = 0.0
            for point in contact.points:
                n = np.asarray(point.normal, dtype=float)
                impulse = np.asarray(point.impulse, dtype=float)
                impulse_n += abs(float(np.dot(impulse, n)))
                penetration = max(penetration, max(0.0, -float(point.separation)))
            robot_stand_rows.append({
                "bodies": bodies, "points": len(contact.points),
                "normal_impulse_Ns": impulse_n, "normal_force_N": impulse_n / DT,
                "max_penetration_m": penetration,
            })
        if "file015_bottle" not in bodies:
            continue
        impulse_n = 0.0
        tangent_impulse = 0.0
        penetration = 0.0
        signed_support_impulse = 0.0
        upward_support_impulse = 0.0
        support_normal_z = -1.0
        bottle_index = bodies.index("file015_bottle")
        for point in contact.points:
            n = np.asarray(point.normal, dtype=float)
            impulse = np.asarray(point.impulse, dtype=float)
            signed = float(np.dot(impulse, n))
            impulse_n += abs(signed)
            tangent_impulse += float(np.linalg.norm(impulse - signed * n))
            penetration = max(penetration, max(0.0, -float(point.separation)))
            if bottle_index == 0:
                impulse_on_bottle, normal_on_bottle = impulse, n
            else:
                impulse_on_bottle, normal_on_bottle = -impulse, -n
            support_normal_z = max(support_normal_z, float(normal_on_bottle[2]))
            if SUPPORT_ACTOR in bodies and normal_on_bottle[2] >= 0.7:
                signed_on_bottle = float(np.dot(impulse_on_bottle, normal_on_bottle))
                if signed_on_bottle > 0.0:
                    signed_support_impulse += signed_on_bottle
                    upward_support_impulse += max(0.0, float(impulse_on_bottle[2]))
        force_n = impulse_n / DT
        for finger in finger_names:
            if finger in bodies:
                forces[finger] += force_n
        if SUPPORT_ACTOR in bodies:
            support_force_by_actor[SUPPORT_ACTOR] = (
                support_force_by_actor.get(SUPPORT_ACTOR, 0.0) + signed_support_impulse / DT)
        bottle_rows.append({
            "bodies": bodies, "points": len(contact.points),
            "normal_impulse_Ns": impulse_n, "normal_force_N": force_n,
            "tangent_impulse_Ns": tangent_impulse,
            "max_penetration_m": penetration,
            "support_signed_normal_impulse_Ns": signed_support_impulse,
            "support_upward_impulse_Ns": upward_support_impulse,
            "support_normal_z": support_normal_z,
        })
    return forces, support_force_by_actor, bottle_rows, robot_stand_rows


class ContactStateMachine:
    """Bilateral grasp gate and support-authorized release gate."""
    def __init__(self, finger_names, support_actor, normal_force_threshold_n,
                 stable_ticks, loss_ticks, support_ticks):
        self.finger_names = tuple(finger_names)
        self.support_actor = support_actor
        self.normal_force_threshold_n = float(normal_force_threshold_n)
        self.stable_ticks = int(stable_ticks)
        self.loss_ticks = int(loss_ticks)
        self.support_ticks = int(support_ticks)
        self.state = "OPEN"
        self.close_streak = 0
        self.loss_streak = 0
        self.support_streak = 0
        self.open_requested = False

    def begin_close(self):
        self.state = "CLOSING"

    def observe_close(self, forces):
        bilateral = all(float(forces.get(n, 0.0)) >= self.normal_force_threshold_n
                        for n in self.finger_names)
        self.close_streak = self.close_streak + 1 if bilateral else 0
        if self.close_streak >= self.stable_ticks:
            self.state = "GRASPED"
            return True
        return False

    def begin_lift(self):
        if self.state != "GRASPED":
            raise RuntimeError("cannot lift before stable bilateral contact")
        self.state = "LIFTING"
        self.loss_streak = 0

    def observe_contact_hold(self, forces):
        bilateral = all(float(forces.get(n, 0.0)) >= self.normal_force_threshold_n
                        for n in self.finger_names)
        self.loss_streak = 0 if bilateral else self.loss_streak + 1
        if self.loss_streak >= self.loss_ticks:
            self.state = "ABORTED_CONTACT_LOST"
            return False
        return True

    def begin_support_check(self):
        self.state = "WAIT_SUPPORT"
        self.support_streak = 0

    def observe_support(self, actor, signed_upward_normal_force_n, geometry_known):
        qualified = (geometry_known and actor == self.support_actor
                     and float(signed_upward_normal_force_n) >= self.normal_force_threshold_n)
        self.support_streak = self.support_streak + 1 if qualified else 0
        if self.support_streak >= self.support_ticks:
            self.state = "SUPPORTED"
            return True
        return False

    def request_open(self):
        self.open_requested = True
        if self.state == "SUPPORTED":
            self.state = "RELEASED"
            return True
        return False


def hermite_state(u, duration, q0, q1):
    """Cubic Hermite position/velocity with zero velocities at both ends."""
    u = float(np.clip(u, 0.0, 1.0))
    u2, u3 = u * u, u * u * u
    h00, h01 = 2 * u3 - 3 * u2 + 1, -2 * u3 + 3 * u2
    q = h00 * q0 + h01 * q1
    qd = ((6 * u2 - 6 * u) * q0 + (-6 * u2 + 6 * u) * q1) / duration
    qdd = ((12 * u - 6) * q0 + (-12 * u + 6) * q1) / (duration * duration)
    return q, qd, qdd


def hermite_duration(q0, q1, velocity_limits):
    delta = np.abs(q1 - q0)
    active = delta > 1e-10
    min_s = (float(np.max(1.5 * delta[active] / velocity_limits[active]))
             if np.any(active) else DT)
    duration = max(180 * DT, min_s)
    ticks = max(1, int(math.ceil(duration / DT)))
    return ticks * DT, ticks


def make_reference(mode, q0, q1, velocity_limits, duration_h, ticks_h):
    delta = q1 - q0
    if mode == "hermite":
        samples = []
        for tick in range(1, ticks_h + 1):
            u = tick / ticks_h
            q, qd, qdd = hermite_state(u, duration_h, q0, q1)
            samples.append((tick * DT, q, qd, qdd, u))
        return samples, {"duration_s": duration_h, "ticks": ticks_h,
                         "phase_limits": None, "ruckig_result": None}
    from ruckig import InputParameter, Ruckig, Trajectory
    active = np.abs(delta) > 1e-10
    phase_v = (float(np.min(velocity_limits[active] / np.abs(delta[active])))
               if np.any(active) else 1.0)
    phase_a = 6.0 / (duration_h * duration_h)
    phase_j = 12.0 / (duration_h * duration_h * duration_h)
    otg = Ruckig(1, DT)
    inp = InputParameter(1)
    traj = Trajectory(1)
    inp.current_position = [0.0]
    inp.current_velocity = [0.0]
    inp.current_acceleration = [0.0]
    inp.target_position = [1.0]
    inp.target_velocity = [0.0]
    inp.target_acceleration = [0.0]
    inp.max_velocity = [phase_v]
    inp.max_acceleration = [phase_a]
    inp.max_jerk = [phase_j]
    result = otg.calculate(inp, traj)
    duration = float(traj.duration)
    if not math.isfinite(duration) or duration <= 0.0:
        raise RuntimeError(f"Ruckig failed to create trajectory: {result}")
    ticks = max(1, int(math.ceil(duration / DT)))
    samples = []
    for tick in range(1, ticks + 1):
        t = min(tick * DT, duration)
        pos, vel, acc = traj.at_time(t)
        samples.append((tick * DT, q0 + delta * float(pos[0]),
                        delta * float(vel[0]), delta * float(acc[0]), float(pos[0])))
    qd = np.asarray([x[2] for x in samples])
    if np.any(np.abs(qd) > velocity_limits[None, :] + 1e-6):
        raise AssertionError("Ruckig path exceeds an URDF velocity limit")
    return samples, {"duration_s": duration, "ticks": ticks,
                     "phase_limits": {"max_velocity": phase_v,
                                      "max_acceleration": phase_a,
                                      "max_jerk": phase_j},
                     "ruckig_result": str(result)}


def urdf_joint_velocity_limits(urdf, names):
    root = ET.parse(urdf).getroot()
    limits = {}
    for joint in root.findall("joint"):
        item = joint.find("limit")
        if joint.get("name") in names and item is not None:
            limits[joint.get("name")] = float(item.attrib["velocity"])
    missing = sorted(set(names) - set(limits))
    if missing:
        raise ValueError(f"URDF velocity limits missing for {missing}")
    return np.asarray([limits[n] for n in names], dtype=float), limits


def pad_pose(robot):
    T = robot.find_link_by_name("right_gripper_link").get_entity_pose().to_transformation_matrix()
    T = T.copy()
    T[:3, 3] += PAD_FWD * T[:3, 0]
    return T


def pose_error(actual, target):
    mm = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]) * 1000.0)
    deg = float(np.degrees(Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude()))
    return mm, deg


def record_step(robot, bottle, pad_target, forces, support_forces, bottle_contacts, robot_stand_contacts):
    q = robot.get_qpos().copy()
    qd = robot.get_qvel().copy() if hasattr(robot, "get_qvel") else np.zeros_like(q)
    Tobj = bottle.get_pose().to_transformation_matrix()
    Tpad = pad_pose(robot)
    rel = np.linalg.solve(Tpad, Tobj)
    pos_err, ori_err = pose_error(Tpad, pad_target)
    return {
        "robot_qpos": q.tolist(), "robot_qvel": qd.tolist(),
        "bottle_pose": Tobj.tolist(), "pad_pose": Tpad.tolist(),
        "pad_target_error_mm": pos_err, "pad_target_error_deg": ori_err,
        "finger_normal_force_N": forces,
        "support_force_by_actor_N": support_forces,
        "bottle_contacts": bottle_contacts,
        "robot_stand_contacts": robot_stand_contacts,
        "relative_pose": rel.tolist(),
    }


def max_consecutive(flags):
    best = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        best = max(best, current)
    return best


def self_test():
    names = ("right_gripper_finger_link1", "right_gripper_finger_link2")
    f = MIN_NORMAL_FORCE_N * 2.0
    gate = ContactStateMachine(names, SUPPORT_ACTOR, MIN_NORMAL_FORCE_N,
                               CONTACT_STABLE_TICKS, CONTACT_LOSS_TICKS, CONTACT_STABLE_TICKS)
    gate.begin_close()
    for _ in range(CONTACT_STABLE_TICKS):
        stable = gate.observe_close({names[0]: f, names[1]: f})
    assert stable and gate.state == "GRASPED"
    gate.begin_lift()
    assert gate.observe_contact_hold({names[0]: f, names[1]: f})
    assert gate.observe_contact_hold({names[0]: 0.0, names[1]: f})
    assert gate.observe_contact_hold({names[0]: 0.0, names[1]: f})
    assert gate.observe_contact_hold({names[0]: 0.0, names[1]: f}) is False
    assert gate.state == "ABORTED_CONTACT_LOST"
    unknown = ContactStateMachine(names, SUPPORT_ACTOR, MIN_NORMAL_FORCE_N,
                                  CONTACT_STABLE_TICKS, CONTACT_LOSS_TICKS, CONTACT_STABLE_TICKS)
    unknown.begin_support_check()
    for _ in range(CONTACT_STABLE_TICKS * 2):
        unknown.observe_support(SUPPORT_ACTOR, f, False)
    assert unknown.request_open() is False
    known = ContactStateMachine(names, SUPPORT_ACTOR, MIN_NORMAL_FORCE_N,
                                CONTACT_STABLE_TICKS, CONTACT_LOSS_TICKS, CONTACT_STABLE_TICKS)
    known.begin_support_check()
    for _ in range(CONTACT_STABLE_TICKS):
        can_release = known.observe_support(SUPPORT_ACTOR, f, True)
    assert can_release and known.request_open()
    blocked = ContactStateMachine(names, SUPPORT_ACTOR, MIN_NORMAL_FORCE_N,
                                  CONTACT_STABLE_TICKS, CONTACT_LOSS_TICKS, CONTACT_STABLE_TICKS)
    blocked.begin_support_check()
    for _ in range(CONTACT_STABLE_TICKS):
        blocked.observe_support("unrelated_actor", f, True)
    assert blocked.request_open() is False
    q0, q1 = np.array([0.2, -0.4]), np.array([0.5, 0.1])
    qs, vs, _ = hermite_state(0.0, 0.8, q0, q1)
    qe, ve, _ = hermite_state(1.0, 0.8, q0, q1)
    assert np.allclose(qs, q0) and np.allclose(qe, q1)
    assert np.allclose(vs, 0.0) and np.allclose(ve, 0.0)
    return {"contact_gate": "pass", "support_gate": "pass",
            "hermite_endpoints": "pass", "min_normal_force_N": MIN_NORMAL_FORCE_N}


def run_control(mode, out, input_dir):
    sys.path.insert(0, str(STAGE))
    from stage0_render import _build_scene, base_pose, build_joint_indices, solve_arm, rg, bp
    trace, warm, openings = inputs(input_dir)
    frame = 4326
    row = warm[frame]
    i = int(np.flatnonzero(trace["src_frames"] == frame)[0])
    objT = trace["T_world_object"][i].copy()
    padT = trace["T_world_pad"][i].copy()
    pad_target = padT.copy()
    base_se2 = trace["base_se2"][i].astype(float)
    scene, robot = _build_scene()
    joints = robot.get_active_joints()
    names = {j.get_name(): k for k, j in enumerate(joints)}
    robot.set_root_pose(base_pose(*base_se2))
    q = robot.get_qpos().copy()
    arm, torso, fingers, left = build_joint_indices(robot)
    selected = np.asarray(arm + torso, dtype=int)
    selected_names = [joints[k].get_name() for k in selected]
    finger_joint_names = [joints[k].get_name() for k in fingers]
    finger_contact_names = ("right_gripper_finger_link1", "right_gripper_finger_link2")
    left_ids = [names[f"left_arm_joint{k}"] for k in range(1, 7)]
    for idx, value in zip(left_ids, rg.R1_LEFT_START):
        q[idx] = float(value)
    for k, value in enumerate(rg.R1_RIGHT_PARK, 1):
        q[names[f"right_arm_joint{k}"]] = float(value)
    for k in range(1, 5):
        q[names[f"torso_joint{k}"]] = float(row[f"torso_joint_{k}_rad"])
    for k in range(1, 7):
        q[names[f"right_arm_joint{k}"]] = float(row[f"right_arm_joint_{k}_rad"])
    for k in range(1, 3):
        q[names[f"right_gripper_finger_joint{k}"]] = INITIAL_FINGER_OPENING_M
        q[names[f"left_gripper_finger_joint{k}"]] = 0.0
    robot.set_qpos(q)
    if hasattr(robot, "set_qvel"):
        robot.set_qvel(np.zeros_like(robot.get_qvel()))
    for k, joint in enumerate(joints):
        joint.set_drive_property(stiffness=1000.0, damping=200.0)
        joint.set_drive_target(float(q[k]))
        joint.set_drive_velocity_target(0.0)
    mesh = trimesh.load(input_dir / "bottle_collision_hull.obj", force="mesh", process=False)
    _, stand_top = add_stand(scene, mesh, objT)
    bottle = add_bottle(scene, input_dir / "bottle_collision_hull.obj", objT)
    rg.step_sim(scene, robot, 150)
    settle_forces, settle_support, settle_bottle_contacts, settle_robot_stand = normal_contact_snapshot(scene)
    vel_names = selected_names + finger_joint_names
    velocity_all, velocity_map = urdf_joint_velocity_limits(URDF, vel_names)
    finger_vlim = np.asarray([velocity_map[n] for n in finger_joint_names])
    finger_cmd = np.asarray([robot.get_qpos()[k] for k in fingers], dtype=float)
    finger_start = finger_cmd.copy()
    close_target = np.asarray(openings[frame], dtype=float)
    controller = ContactStateMachine(
        finger_contact_names, SUPPORT_ACTOR, MIN_NORMAL_FORCE_N,
        CONTACT_STABLE_TICKS, CONTACT_LOSS_TICKS, CONTACT_STABLE_TICKS)
    controller.begin_close()
    close_trace = []
    stable = False
    close_ticks = 0

    def simulate_contact_tick(phase, tick, finger_slew_rate):
        nonlocal stable, close_ticks
        for k, idx in enumerate(fingers):
            joints[idx].set_drive_target(float(finger_cmd[k]))
            joints[idx].set_drive_velocity_target(0.0)
        rg.step_sim(scene, robot, 1)
        forces, supports, bottle_rows, stand_rows = normal_contact_snapshot(scene)
        stable = controller.observe_close(forces)
        rec = record_step(robot, bottle, padT, forces, supports, bottle_rows, stand_rows)
        rec.update({"tick": close_ticks, "phase": phase,
                    "local_tick": tick, "finger_target_m": finger_cmd.tolist(),
                    "finger_slew_rate_m_s": finger_slew_rate.tolist(),
                    "finger_actual_q_m": [float(robot.get_qpos()[idx]) for idx in fingers],
                    "stable_bilateral_ticks": controller.close_streak,
                    "support_geometry_known": SUPPORT_GEOMETRY_KNOWN})
        close_trace.append(rec)
        close_ticks += 1
        return forces

    force_cap_exceeded = False
    for tick in range(CLOSE_TIMEOUT_TICKS):
        slew_rate = np.zeros(2)
        moved = False
        for k, _idx in enumerate(fingers):
            delta = close_target[k] - finger_cmd[k]
            if abs(delta) > CONTROL_THRESHOLD_EPS:
                step = min(abs(delta), NOMINAL_CLOSE_RATE_M_S * DT, finger_vlim[k] * DT)
                finger_cmd[k] += math.copysign(step, delta)
                slew_rate[k] = math.copysign(NOMINAL_CLOSE_RATE_M_S, delta)
                moved = moved or step > CONTROL_THRESHOLD_EPS
        if not moved:
            break
        forces = simulate_contact_tick("nominal_rate_limited_close", tick, slew_rate)
        if any(force > MAX_NORMAL_FORCE_N for force in forces.values()):
            force_cap_exceeded = True
            break
    nominal_target_reached = bool(np.all(np.abs(finger_cmd - close_target) <= CONTROL_THRESHOLD_EPS))
    if nominal_target_reached and not force_cap_exceeded:
        for tick in range(NOMINAL_FORCE_HOLD_TICKS):
            forces = simulate_contact_tick("nominal_force_hold", tick, np.zeros(2))
            if any(force > MAX_NORMAL_FORCE_N for force in forces.values()):
                force_cap_exceeded = True
                break
    preload_extra_m = np.zeros(2)
    if not stable and not force_cap_exceeded and nominal_target_reached:
        for tick in range(max(0, CLOSE_TIMEOUT_TICKS - close_ticks)):
            before, _, _, _ = normal_contact_snapshot(scene)
            slew_rate = np.zeros(2)
            moved = False
            for k, name in enumerate(finger_contact_names):
                remaining = FORCE_FEEDBACK_MAX_EXTRA_M - preload_extra_m[k]
                if before[name] < MIN_NORMAL_FORCE_N and remaining > CONTROL_THRESHOLD_EPS:
                    step = min(FORCE_FEEDBACK_RATE_M_S * DT,
                               finger_vlim[k] * DT, remaining)
                    finger_cmd[k] -= step
                    preload_extra_m[k] += step
                    slew_rate[k] = -FORCE_FEEDBACK_RATE_M_S
                    moved = True
            if not moved:
                if controller.close_streak == 0:
                    break
                phase = "force_contact_stability_hold"
            else:
                phase = "bounded_force_feedback_preload"
            forces = simulate_contact_tick(phase, tick, slew_rate)
            if any(force > MAX_NORMAL_FORCE_N for force in forces.values()):
                force_cap_exceeded = True
                break
            if stable:
                break
    if force_cap_exceeded:
        controller.state = "ABORTED_FORCE_CAP"
    close_gate = stable and not force_cap_exceeded
    close_timeout = close_ticks >= CLOSE_TIMEOUT_TICKS and not close_gate and not force_cap_exceeded
    if close_gate:
        for tick in range(GRASP_HOLD_TICKS):
            simulate_contact_tick("grasp_hold", tick, np.zeros(2))
            if not controller.observe_contact_hold(close_trace[-1]["finger_normal_force_N"]):
                break
    grasp_hold_passed = close_gate and controller.state != "ABORTED_CONTACT_LOST"
    velocity_settle_ticks = 0
    velocity_settle_passed = False
    max_arm_velocity_during_settle = 0.0
    if grasp_hold_passed:
        for tick in range(VELOCITY_SETTLE_TIMEOUT_TICKS):
            for k, idx in enumerate(fingers):
                joints[idx].set_drive_target(float(finger_cmd[k]))
                joints[idx].set_drive_velocity_target(0.0)
            rg.step_sim(scene, robot, 1)
            forces, supports, bottle_rows, stand_rows = normal_contact_snapshot(scene)
            if not controller.observe_contact_hold(forces):
                break
            qd = robot.get_qvel()[selected]
            max_qd = float(np.max(np.abs(qd)))
            max_arm_velocity_during_settle = max(max_arm_velocity_during_settle, max_qd)
            velocity_settle_ticks = velocity_settle_ticks + 1 if max_qd <= VELOCITY_SETTLE_RAD_S else 0
            rec = record_step(robot, bottle, padT, forces, supports, bottle_rows, stand_rows)
            rec.update({"tick": tick, "phase": "arm_velocity_settle",
                        "velocity_settle_streak": velocity_settle_ticks,
                        "arm_torso_velocity_max_rad_s": max_qd,
                        "finger_target_m": finger_cmd.tolist()})
            close_trace.append(rec)
            if velocity_settle_ticks >= VELOCITY_SETTLE_TICKS:
                velocity_settle_passed = True
                break
    lift_trace = []
    final_hold_trace = []
    release_trace = []
    ik = None
    reference_meta = None
    start_pad = None
    start_obj = None
    rel0 = None
    q0 = q1 = None
    max_slip_mm = 0.0
    max_rotation_slip_deg = 0.0
    slip_over = []
    failure = None
    if force_cap_exceeded:
        failure = "finger_normal_force_exceeded_3N"
    elif close_timeout:
        failure = "close_timeout_no_stable_bilateral_contact"
    elif not close_gate:
        failure = "bounded_force_preload_exhausted_without_stable_bilateral_contact"
    elif not grasp_hold_passed:
        failure = "bilateral_contact_lost_during_grasp_hold"
    elif not velocity_settle_passed:
        failure = "arm_velocity_did_not_settle_within_timeout"
    else:
        controller.begin_lift()
        qsave = robot.get_qpos().copy()
        vsave = robot.get_qvel().copy() if hasattr(robot, "get_qvel") else None
        start_pad = pad_pose(robot)
        start_obj = bottle.get_pose().to_transformation_matrix()
        rel0 = np.linalg.solve(start_pad, start_obj)
        # The grasp can move the arm away from its nominal D pose. Measure the
        # post-close pad pose first so the requested lift remains a true 50 mm.
        pad_target = start_pad.copy()
        pad_target[:3, 3] += np.array([0.0, 0.0, PAD_LIFT_M])
        target_bottle_z = float(start_obj[2, 3] + PAD_LIFT_M)
        limits = np.vstack((bp._limits("right"),
                            [joints[idx].get_limits()[0] for idx in torso]))
        limits[6:, 0] = np.maximum(limits[6:, 0], -0.25)
        limits[6:, 1] = np.minimum(limits[6:, 1], 0.25)
        neutral = np.r_[np.asarray(rg.R1_RIGHT_PARK, dtype=float), np.zeros(4)]
        q0 = np.asarray([qsave[idx] for idx in selected], dtype=float)
        measured_start_qd = np.asarray([vsave[idx] for idx in selected], dtype=float)
        q1, pos_m, angle_rad, source = solve_arm(
            robot, selected, (pad_target[:3, 3], pad_target[:3, :3]),
            q0.copy(), neutral, limits)
        robot.set_qpos(qsave)
        if vsave is not None:
            robot.set_qvel(vsave)
        ik = {"position_error_m": pos_m, "orientation_error_rad": angle_rad,
              "seed_source": source, "realized_start_q": q0.tolist(),
              "measured_start_qvel_rad_s": measured_start_qd.tolist(),
              "target_q": q1.tolist()}
        if pos_m > MAX_BOTTLE_TARGET_ERROR_M or angle_rad > 0.05:
            failure = "lift_ik_outside_5mm_or_0.05rad"
        else:
            joint_velocity_limits = np.asarray([velocity_map[n] for n in selected_names], dtype=float)
            hermite_duration_s, hermite_ticks = hermite_duration(q0, q1, joint_velocity_limits)
            reference, reference_meta = make_reference(
                mode, q0, q1, joint_velocity_limits, hermite_duration_s, hermite_ticks)
            lift_aborted = False
            last_q_command = q0.copy()
            for tick, (time_s, qcmd, qdcmd, qddcmd, progress) in enumerate(reference):
                for k, idx in enumerate(selected):
                    joints[idx].set_drive_target(float(qcmd[k]))
                    joints[idx].set_drive_velocity_target(float(qdcmd[k]))
                for k, idx in enumerate(fingers):
                    joints[idx].set_drive_target(float(finger_cmd[k]))
                    joints[idx].set_drive_velocity_target(0.0)
                rg.step_sim(scene, robot, 1)
                forces, supports, bottle_rows, stand_rows = normal_contact_snapshot(scene)
                keep_contact = controller.observe_contact_hold(forces)
                rec = record_step(robot, bottle, pad_target, forces, supports, bottle_rows, stand_rows)
                rel = np.asarray(rec["relative_pose"])
                slip_mm = float(np.linalg.norm(rel[:3, 3] - rel0[:3, 3]) * 1000.0)
                rot_deg = float(np.degrees(Rotation.from_matrix(
                    rel0[:3, :3].T @ rel[:3, :3]).magnitude()))
                max_slip_mm = max(max_slip_mm, slip_mm)
                max_rotation_slip_deg = max(max_rotation_slip_deg, rot_deg)
                slip_over.append(slip_mm > MAX_FINAL_RELATIVE_SLIP_M * 1000.0)
                rec.update({"tick": tick, "phase": "lift", "reference_time_s": time_s,
                            "reference_progress": progress, "reference_acceleration": qddcmd.tolist(),
                            "arm_torso_command_q": qcmd.tolist(),
                            "arm_torso_command_qvel_rad_s": qdcmd.tolist(),
                            "finger_target_m": finger_cmd.tolist(),
                            "relative_translation_slip_mm": slip_mm,
                            "relative_rotation_slip_deg": rot_deg})
                lift_trace.append(rec)
                last_q_command = np.asarray(qcmd, dtype=float)
                if not keep_contact:
                    failure = "bilateral_contact_lost_during_lift"
                    lift_aborted = True
                    break
            if lift_aborted:
                controller.state = "ABORTED_CONTACT_LOST"
                final_arm_target = np.asarray([robot.get_qpos()[idx] for idx in selected])
            else:
                final_arm_target = q1.copy()
                controller.begin_support_check()
            for tick in range(FINAL_HOLD_TICKS):
                for k, idx in enumerate(selected):
                    joints[idx].set_drive_target(float(final_arm_target[k]))
                    joints[idx].set_drive_velocity_target(0.0)
                for k, idx in enumerate(fingers):
                    joints[idx].set_drive_target(float(finger_cmd[k]))
                    joints[idx].set_drive_velocity_target(0.0)
                rg.step_sim(scene, robot, 1)
                forces, supports, bottle_rows, stand_rows = normal_contact_snapshot(scene)
                if controller.state in ("LIFTING", "WAIT_SUPPORT"):
                    controller.observe_contact_hold(forces)
                support_force = supports.get(SUPPORT_ACTOR, 0.0)
                if controller.state == "WAIT_SUPPORT":
                    controller.observe_support(
                        SUPPORT_ACTOR if support_force > 0.0 else None,
                        support_force, SUPPORT_GEOMETRY_KNOWN)
                rec = record_step(robot, bottle, pad_target, forces, supports, bottle_rows, stand_rows)
                rel = np.asarray(rec["relative_pose"])
                slip_mm = float(np.linalg.norm(rel[:3, 3] - rel0[:3, 3]) * 1000.0)
                rot_deg = float(np.degrees(Rotation.from_matrix(
                    rel0[:3, :3].T @ rel[:3, :3]).magnitude()))
                max_slip_mm = max(max_slip_mm, slip_mm)
                max_rotation_slip_deg = max(max_rotation_slip_deg, rot_deg)
                slip_over.append(slip_mm > MAX_FINAL_RELATIVE_SLIP_M * 1000.0)
                rec.update({"tick": tick, "phase": "final_hold",
                            "arm_torso_command_q": final_arm_target.tolist(),
                            "finger_target_m": finger_cmd.tolist(),
                            "relative_translation_slip_mm": slip_mm,
                            "relative_rotation_slip_deg": rot_deg,
                            "support_candidate_force_N": support_force,
                            "support_streak": controller.support_streak})
                final_hold_trace.append(rec)
            release_authorized = controller.request_open()
            physical_open_command_issued = False
            if release_authorized:
                physical_open_command_issued = True
                open_target = np.full(2, INITIAL_FINGER_OPENING_M)
                for tick in range(CLOSE_TIMEOUT_TICKS):
                    open_velocity = np.zeros(2)
                    for k, idx in enumerate(fingers):
                        delta = open_target[k] - finger_cmd[k]
                        step = min(abs(delta), finger_vlim[k] * DT)
                        finger_cmd[k] += math.copysign(step, delta) if step > 0 else 0.0
                        open_velocity[k] = math.copysign(step / DT, delta) if step > 0 else 0.0
                        joints[idx].set_drive_target(float(finger_cmd[k]))
                        joints[idx].set_drive_velocity_target(float(open_velocity[k]))
                    rg.step_sim(scene, robot, 1)
                    forces, supports, bottle_rows, stand_rows = normal_contact_snapshot(scene)
                    rec = record_step(robot, bottle, pad_target, forces, supports, bottle_rows, stand_rows)
                    rec.update({"tick": tick, "phase": "support_gated_open",
                                "finger_target_m": finger_cmd.tolist(),
                                "finger_target_velocity_m_s": open_velocity.tolist()})
                    release_trace.append(rec)
                    if np.all(np.abs(open_target - finger_cmd) <= CONTROL_THRESHOLD_EPS):
                        break
        if failure is not None:
            release_authorized = False
            physical_open_command_issued = False
        if failure is None:
            final_object_pose = bottle.get_pose().to_transformation_matrix()
            final_pad_pose = pad_pose(robot)
            final_height_error_mm = float((final_object_pose[2, 3] - target_bottle_z) * 1000.0)
            target_height_errors = [abs(float((np.asarray(x["bottle_pose"])[2, 3] - target_bottle_z) * 1000.0))
                                    for x in final_hold_trace]
            final_hold_slips = [float(x["relative_translation_slip_mm"]) for x in final_hold_trace]
            final_support_rows = [x for x in final_hold_trace[-1]["bottle_contacts"]
                                  if SUPPORT_ACTOR in x["bodies"]] if final_hold_trace else []
            no_sustained_slip = max_consecutive(slip_over) < MAX_SUSTAINED_SLIP_TICKS
            lift_reached = bool(lift_trace and controller.state in ("WAIT_SUPPORT", "SUPPORTED", "RELEASED"))
            hold_ok = bool(
                len(final_hold_trace) == FINAL_HOLD_TICKS
                and max(target_height_errors, default=float("inf")) <= MAX_BOTTLE_TARGET_ERROR_M * 1000.0
                and max(final_hold_slips, default=float("inf")) <= MAX_FINAL_RELATIVE_SLIP_M * 1000.0
                and no_sustained_slip
                and not any(x["support_signed_normal_impulse_Ns"] > 1e-8 for x in final_support_rows)
            )
        else:
            final_object_pose = bottle.get_pose().to_transformation_matrix()
            final_pad_pose = pad_pose(robot)
            final_height_error_mm = float((final_object_pose[2, 3] - target_bottle_z) * 1000.0)
            final_support_rows = []
            no_sustained_slip = max_consecutive(slip_over) < MAX_SUSTAINED_SLIP_TICKS
            lift_reached = False
            hold_ok = False
            release_authorized = False
            physical_open_command_issued = False
    if not (failure is None and close_gate and grasp_hold_passed and velocity_settle_passed):
        release_authorized = False
        physical_open_command_issued = False
        final_object_pose = bottle.get_pose().to_transformation_matrix()
        final_pad_pose = pad_pose(robot)
        target_bottle_z = float((start_obj if start_obj is not None else objT)[2, 3] + PAD_LIFT_M)
        final_height_error_mm = float((final_object_pose[2, 3] - target_bottle_z) * 1000.0)
        final_support_rows = []
        no_sustained_slip = False
        lift_reached = False
        hold_ok = False
    lift_success = bool(
        failure is None and lift_reached and hold_ok
        and abs(final_height_error_mm) <= MAX_BOTTLE_TARGET_ERROR_M * 1000.0
        and max_slip_mm <= MAX_FINAL_RELATIVE_SLIP_M * 1000.0
    )
    success = bool(lift_success and release_authorized
                   and controller.state in ("SUPPORTED", "RELEASED"))
    try:
        ruckig_version = importlib.metadata.version("ruckig")
    except importlib.metadata.PackageNotFoundError:
        ruckig_version = None
    report = {
        "mode": mode,
        "scope": "F4326 full stock R1 SAPIEN close/lift; diagnostic free bottle on stand; no weld.",
        "repo_root": str(REPO_ROOT.resolve()),
        "input_dir": str(input_dir.resolve()),
        "urdf_path": str(URDF.resolve()),
        "stage0_path": str(STAGE.resolve()),
        "source_frame": 4326,
        "base_se2": base_se2.tolist(),
        "simulation_dt_s": DT,
        "prelift_settle_ticks": 150,
        "mass_kg": MASS,
        "pad_lift_target_m": PAD_LIFT_M,
        "pad_target_world": pad_target.tolist() if start_pad is not None else None,
        "source_bottle_pose_world": objT.tolist(),
        "postclose_bottle_pose_world": (start_obj.tolist() if start_obj is not None else None),
        "postclose_pad_pose_world": (start_pad.tolist() if start_pad is not None else None),
        "initial_bottle_z_m": float(objT[2, 3]),
        "target_bottle_z_m": (target_bottle_z if start_obj is not None else float(objT[2, 3] + PAD_LIFT_M)),
        "stand_top_world_z_m": stand_top,
        "contact_controller": {
            "per_finger_normal_force_min_N": MIN_NORMAL_FORCE_N,
            "friction_coefficient_assumed_for_threshold": FRICTION_COEFFICIENT,
            "gravity_threshold_margin": GRAVITY_FORCE_MARGIN,
            "per_finger_normal_force_cap_N": MAX_NORMAL_FORCE_N,
            "bilateral_stable_ticks": CONTACT_STABLE_TICKS,
            "close_timeout_ticks": CLOSE_TIMEOUT_TICKS,
            "nominal_close_command_rate_m_s": NOMINAL_CLOSE_RATE_M_S,
            "nominal_force_hold_ticks": NOMINAL_FORCE_HOLD_TICKS,
            "force_feedback_rate_m_s": FORCE_FEEDBACK_RATE_M_S,
            "force_feedback_max_extra_m": FORCE_FEEDBACK_MAX_EXTRA_M,
            "force_feedback_extra_by_finger_m": preload_extra_m.tolist(),
            "postclose_grasp_hold_ticks": GRASP_HOLD_TICKS,
            "contact_loss_abort_ticks": CONTACT_LOSS_TICKS,
            "arm_velocity_settle_threshold_rad_s": VELOCITY_SETTLE_RAD_S,
            "arm_velocity_settle_required_ticks": VELOCITY_SETTLE_TICKS,
            "arm_velocity_settle_timeout_ticks": VELOCITY_SETTLE_TIMEOUT_TICKS,
            "finger_urdf_velocity_limits_m_s": {n: velocity_map[n] for n in finger_joint_names},
        },
        "settle_finger_normal_force_N": settle_forces,
        "settle_support_force_by_actor_N": settle_support,
        "settle_bottle_contact_rows": settle_bottle_contacts,
        "settle_robot_stand_contact_rows": settle_robot_stand,
        "nominal_close_start_actual_m": finger_start.tolist(),
        "nominal_close_target_m": close_target.tolist(),
        "nominal_close_target_reached": nominal_target_reached,
        "close_ticks": close_ticks,
        "close_gate_passed": close_gate,
        "force_cap_exceeded": force_cap_exceeded,
        "grasp_hold_passed": grasp_hold_passed,
        "arm_velocity_settle_passed": velocity_settle_passed,
        "arm_velocity_settle_ticks": velocity_settle_ticks,
        "arm_max_qvel_during_settle_rad_s": max_arm_velocity_during_settle,
        "controller_state": controller.state,
        "ik": ik,
        "reference": reference_meta,
        "ruckig_version": ruckig_version,
        "actual_final_pad_world": final_pad_pose.tolist(),
        "actual_pad_lift_from_lift_start_mm": (
            float((final_pad_pose[2, 3] - start_pad[2, 3]) * 1000.0)
            if start_pad is not None else 0.0),
        "actual_final_bottle_world_pose": final_object_pose.tolist(),
        "actual_final_bottle_height_error_mm": final_height_error_mm,
        "maximum_pad_relative_translation_slip_mm": max_slip_mm,
        "maximum_pad_relative_rotation_slip_deg": max_rotation_slip_deg,
        "no_sustained_slip_over_3mm": no_sustained_slip,
        "lift_reached_trajectory_end": lift_reached,
        "final_hold_passed": hold_ok,
        "physical_lift_success": lift_success,
        "final_hold_support_contact_rows": final_support_rows,
        "release_gate": {
            "designated_actor": SUPPORT_ACTOR,
            "support_geometry_known": SUPPORT_GEOMETRY_KNOWN,
            "positive_signed_upward_normal_impulse_required": True,
            "support_hold_ticks_required": CONTACT_STABLE_TICKS,
            "release_authorized": release_authorized,
            "physical_open_command_issued": physical_open_command_issued,
            "reason": ("source support geometry is unverified" if not SUPPORT_GEOMETRY_KNOWN
                       else "support force gate not satisfied"),
        },
        "failure_reason": failure,
        "success": success,
        "input_sha256": {
            "D_trace": hashlib.sha256((input_dir / "D_geometry_contact_target.npz").read_bytes()).hexdigest(),
            "collision_hull": hashlib.sha256((input_dir / "bottle_collision_hull.obj").read_bytes()).hexdigest(),
            "opening": hashlib.sha256((input_dir / "hull_opening.npz").read_bytes()).hexdigest(),
            "urdf": hashlib.sha256(URDF.read_bytes()).hexdigest(),
        },
        "artifacts": {"result": str((out / "result.json").resolve()),
                      "trace": str((out / "trace.json").resolve())},
    }
    (out / "trace.json").write_text(json.dumps({
        "close_and_hold": close_trace,
        "lift": lift_trace,
        "final_hold": final_hold_trace,
        "support_gated_open": release_trace,
    }, indent=2) + "\n")
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    global REPO_ROOT, WORKSPACE_ROOT, STAGE, URDF, HERE, SUPPORT_ACTOR, SUPPORT_GEOMETRY_KNOWN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("hermite", "ruckig"), default="hermite")
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--support-actor", default=SUPPORT_ACTOR)
    parser.add_argument("--support-geometry-known", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    if args.repo_root:
        REPO_ROOT = args.repo_root.resolve()
        WORKSPACE_ROOT = REPO_ROOT.parent
        STAGE = REPO_ROOT / "examples/egoexplore/ep16/stage0-replay"
        if not args.urdf:
            URDF = WORKSPACE_ROOT / "Ego-Video-to-SIM/libs/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf"
    if args.inputs:
        HERE = args.inputs.resolve()
    if args.urdf:
        URDF = args.urdf.resolve()
    SUPPORT_ACTOR = args.support_actor
    SUPPORT_GEOMETRY_KNOWN = bool(args.support_geometry_known)
    if args.out is None:
        parser.error("--out is required unless --self-test is set")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    run_control(args.mode, args.out, HERE)


if __name__ == "__main__":
    main()

