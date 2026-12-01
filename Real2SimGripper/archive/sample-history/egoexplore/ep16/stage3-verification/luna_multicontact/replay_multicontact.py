#!/usr/bin/env python3
"""Generic continuous R1 replay for one tracked object and arbitrary supports.

Package contract:
  paired_targets.npz: src_frames, video_fps, grip_states, grip[N,2],
    T_world_pad[N,4,4], T_world_object[N,4,4], object_ids[N], support_ids[N].
  geometry.json: objects[id]={mesh, mass_kg, ...}; supports[id]=
    {center, half_extents, yaw}; optional object collision_mesh/texture,
    support_height_m, release_support_fraction, base_reference tolerances.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "scripts"))
from cb_large_range_sim import _build_scene, bp, lrt, rg
from cycle_gate import PairReleaseAdapter


def asset(package, name):
    path = Path(name)
    return path if path.is_absolute() else package / path


def add_object(scene, package, object_id, data, pose, material):
    mesh = asset(package, data["mesh"])
    collision = asset(package, data.get("collision_mesh", data["mesh"]))
    builder = scene.create_actor_builder()
    builder.set_physx_body_type("dynamic")
    builder.add_convex_collision_from_file(str(collision), material=material)
    builder.add_visual_from_file(str(mesh), material=rg._textured_render_material(str(asset(package, data['texture']))) if data.get('texture') else None)
    body = builder.build(name=str(object_id))
    body.set_pose(sapien.Pose(p=pose[:3, 3],
        q=Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]))
    for component in body.get_components():
        if hasattr(component, "mass"):
            component.mass = float(data["mass_kg"])
    return body


def add_supports(scene, supports, material, height):
    for name, data in supports.items():
        center = np.asarray(data["center"], dtype=float)
        yaw = float(data.get("yaw", 0.))
        quat = Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]]
        rg.create_box(scene, sapien.Pose(p=center-[0, 0, height/2], q=quat),
                      [*data["half_extents"], height/2], color=(.55, .58, .6),
                      name=str(name), is_static=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stable-support-frames", type=int, default=3)
    parser.add_argument("--support-fraction", type=float)
    parser.add_argument("--clearance-distance-m", type=float, default=.02)
    parser.add_argument("--open-width-tolerance-m", type=float, default=.003)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed relative to the source frame rate")
    args = parser.parse_args()
    package, out = args.package.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    targets = np.load(package/"paired_targets.npz")
    meta = json.loads((package/"geometry.json").read_text())
    supports, objects = meta["supports"], meta["objects"]
    required = ("src_frames", "video_fps", "grip_states", "grip",
                "T_world_pad", "T_world_object", "object_ids", "support_ids")
    missing = [k for k in required if k not in targets]
    if missing:
        raise ValueError("pair missing fields: " + ", ".join(missing))
    frames = np.asarray(targets["src_frames"], dtype=int)
    states = np.asarray(targets["grip_states"])
    grip = np.asarray(targets["grip"], dtype=float)
    pad = np.asarray(targets["T_world_pad"], dtype=float)
    reference = np.asarray(targets["T_world_object"], dtype=float)
    object_ids = np.asarray(targets["object_ids"]).astype(str)
    support_ids = np.asarray(targets["support_ids"]).astype(str)
    n = len(frames)
    if n < 2 or not np.array_equal(np.diff(frames), np.ones(n-1, dtype=int)):
        raise ValueError("paired trajectory must contain contiguous video frames")
    if any(len(x) != n for x in (states, grip, pad, reference, object_ids, support_ids)):
        raise ValueError("pair arrays must have equal frame counts")
    if grip.shape != (n, 2) or pad.shape != (n, 4, 4) or reference.shape != (n, 4, 4):
        raise ValueError("expected grip[N,2] and pose arrays[N,4,4]")
    if not np.isfinite(grip).all() or not np.isfinite(pad).all() or not np.isfinite(reference).all():
        raise ValueError("pair contains non-finite targets")
    object_names = set(object_ids)
    if len(object_names) != 1:
        raise ValueError("this runtime supports one tracked object across multiple supports")
    object_id = next(iter(object_names))
    if object_id not in objects:
        raise ValueError(f"no geometry.objects entry for {object_id}")
    active_supports = set(support_ids) - {""}
    if not active_supports or not active_supports <= set(supports):
        raise ValueError("support_ids must name geometry.supports entries")
    fps = float(np.asarray(targets["video_fps"]).reshape(-1)[0])
    if not np.isfinite(fps) or fps <= 0 or fps > 250:
        raise ValueError("video_fps must be in (0,250]")
    if not np.isfinite(args.speed) or not 0 < args.speed <= 1:
        raise ValueError("speed must be in (0,1]")
    playback_fps = fps * args.speed
    mass = float(objects[object_id]["mass_kg"])
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("object mass_kg must be positive")
    support_fraction = args.support_fraction
    if support_fraction is None:
        support_fraction = float(meta.get("release_support_fraction", .5))
    if (not 0 < support_fraction <= 1 or args.stable_support_frames < 1
            or args.clearance_distance_m <= 0 or args.open_width_tolerance_m <= 0):
        raise ValueError("support fraction and stable frame count must be positive")

    scene, robot = _build_scene(planar_base=True)
    if not np.isclose(scene.get_timestep(), 1/250):
        raise ValueError("R1 scene must run at 250 Hz")
    material = scene.create_physical_material(1., .9, 0.)
    add_supports(scene, supports, material, float(meta.get("support_height_m", .045)))
    body = add_object(scene, package, object_id, objects[object_id], reference[0], material)

    joints = robot.get_active_joints()
    ji = {joint.get_name(): i for i, joint in enumerate(joints)}
    planar = [ji[name] for name in ("planar_joint_x", "planar_joint_y", "planar_joint_yaw")]
    arm = [ji[f"right_arm_joint{i}"] for i in range(1, 7)]
    arm += [ji[f"torso_joint{i}"] for i in range(1, 5)]
    fingers = [ji[f"right_gripper_finger_joint{i}"] for i in (1, 2)]
    left = [ji[f"left_arm_joint{i}"] for i in range(1, 7)]
    q = robot.get_qpos()
    q[left] = rg.R1_LEFT_START
    robot.set_qpos(q)
    limits = np.vstack((bp._limits("right"), [joints[i].get_limits()[0] for i in arm[6:]]))
    for i, joint in enumerate(joints):
        if i in fingers:
            joint.set_drive_property(stiffness=4000., damping=120., force_limit=28.)
        elif i in planar:
            joint.set_drive_property(stiffness=35000., damping=3000., force_limit=5000.)
        else:
            joint.set_drive_property(stiffness=2400., damping=150.)

    base_ref = np.asarray(targets["base_reference_se2"], dtype=float) if "base_reference_se2" in targets else None
    if base_ref is None:
        base_ref = np.zeros((n, 3))
        base_ref[:, :2] = pad[:, :2, 3]
        base_ref[:, 0] -= max(float(d["half_extents"][0]) for d in supports.values()) + .30
    if base_ref.shape != (n, 3) or not np.isfinite(base_ref).all():
        raise ValueError("base_reference_se2 must have shape [N,3]")
    base_ref[:, :2] -= np.asarray(rg.R1_BASE_P)[:2]
    base_ref[:, 2] = np.unwrap(base_ref[:, 2])
    target_p, target_R = pad[:, :3, 3], pad[:, :3, :3]
    base, q_plan, pos_error, ori_error = lrt.solve_wbc_track(
        robot, "right", arm, limits, base_ref[:, 0], base_ref[:, 1],
        list(zip(target_p, target_R)), target_p, bp.se2_pose, bp._gripper_pad_fk,
        ref_yaw=base_ref[:, 2], n_local=1, n_rand=0, max_nfev=70,
        base_range=float(meta.get('base_reference_xy_tolerance_m', .24)),
        yaw_max=np.radians(float(meta.get('base_reference_yaw_tolerance_deg', 30.))),
        base_step_max=.025, joint_step_max=10., w_base=3., w_bcont=1., w_cont=2.,
        q_neutral=np.r_[limits[:6].mean(1), np.zeros(4)],
        initial_seed=np.r_[0., 0., 0., q[arm]])
    if np.max(np.abs(np.diff(base[:, :2], axis=0))) > .025/np.sqrt(2.) + 1e-9:
        raise ValueError("base plan exceeds R1 per-frame travel limit")

    initial_xy = np.asarray(rg.R1_BASE_P)[:2]
    initial_yaw = Rotation.from_quat(np.asarray(rg.R1_BASE_Q)[[1, 2, 3, 0]]).as_euler("xyz")[2]
    base_offset = np.r_[initial_xy, initial_yaw]
    robot.set_root_pose(sapien.Pose())
    q[planar] = base[0] + base_offset
    q[arm], q[fingers] = q_plan[0], grip[0]
    robot.set_qpos(q)
    for joint, value in zip(joints, q):
        joint.set_drive_target(float(value))

    steps = np.diff(np.floor(np.arange(n+1)*250/playback_fps).astype(int))
    gate = PairReleaseAdapter(targets, args.stable_support_frames)
    actual_object = np.empty((n, 4, 4))
    actual_pad = np.empty((n, 4, 4))
    bilateral = np.zeros(n, dtype=bool)
    support_impulse = {name: np.zeros(n) for name in supports}
    authorized = np.zeros(n, dtype=bool)
    withdrawal = np.zeros(n, dtype=bool)
    regrasp_contact = np.zeros(n, dtype=bool)
    measured_width = np.empty(n)
    measured_finger_q = np.empty((n, 2))
    opening_measured = np.zeros(n, dtype=bool)
    pad_object_distance = np.empty(n)
    executed_grip = np.empty((n, 2))
    q_actual = np.empty((n, len(joints)))
    commanded_width = float(np.max(grip[0]))
    finger_links = {f"right_gripper_finger_link{i}" for i in (1, 2)}
    robot_links = {link.entity.get_name() for link in robot.get_links()}
    object_contacts = set()
    withdrawal_seen = False
    release_distance_baseline = None
    previous_measured_width = float(np.max(grip[0]))
    previous_requested_width = float(np.max(grip[0]))
    pad_link = robot.find_link_by_name("right_gripper_link")

    for i, substeps in enumerate(steps):
        object_contacts.clear()
        frame_load = {name: 0. for name in supports}
        previous_base = base[i-1] if i else base[i]
        delta = base[i] - previous_base
        desired_width = float(np.max(grip[i]))
        opening = desired_width > commanded_width
        current_auth = bool(authorized[i-1]) if i else False
        if opening and not current_auth:
            desired_width = commanded_width
        for j, value in zip(arm, q_plan[i]):
            joints[j].set_drive_target(float(value))
        for j in fingers:
            joints[j].set_drive_target(desired_width)
        executed_grip[i] = desired_width
        for sub in range(int(substeps)):
            u = (sub+1)/substeps
            for j, value, velocity in zip(planar, previous_base+delta*u+base_offset, delta*250/substeps):
                joints[j].set_drive_target(float(value))
                joints[j].set_drive_velocity_target(float(velocity))
            rg.step_sim(scene, robot)
            for contact in scene.get_contacts():
                a, b = (body.get_entity().get_name() for body in contact.bodies)
                if object_id not in (a, b):
                    continue
                other = b if a == object_id else a
                if other in supports:
                    for point in contact.points:
                        if abs(float(point.normal[2])) > .8:
                            frame_load[other] += abs(float(point.impulse[2]))
                elif other in finger_links:
                    object_contacts.add(other)
        bilateral[i] = finger_links <= object_contacts
        for name in supports:
            support_impulse[name][i] = frame_load[name]
        actual_object[i] = body.get_pose().to_transformation_matrix()
        actual_pad[i] = pad_link.entity.get_pose().to_transformation_matrix()
        actual_pad[i, :3, 3] += actual_pad[i, :3, 0] * rg.PAD_FWD
        q_actual[i] = robot.get_qpos()
        measured_finger_q[i] = q_actual[i, fingers]
        measured_width[i] = float(np.min(measured_finger_q[i]))
        pad_object_distance[i] = float(np.linalg.norm(actual_pad[i, :3, 3]-actual_object[i, :3, 3]))
        if current_auth and release_distance_baseline is None:
            release_distance_baseline = pad_object_distance[i]
        opening_measured[i] = bool(
            current_auth and measured_width[i] >= desired_width-args.open_width_tolerance_m)
        withdrawal_clear = bool(
            current_auth and opening_measured[i] and not object_contacts
            and release_distance_baseline is not None
            and pad_object_distance[i] >= release_distance_baseline+args.clearance_distance_m)
        withdrawal[i] = withdrawal_clear
        key = (object_id, support_ids[i])
        thresholds = {key: support_fraction*mass*9.81*int(substeps)/250}
        loads = {key: frame_load.get(support_ids[i], 0.)}
        bilateral_map = {key: bilateral[i]}
        auth = gate.update(i, loads, thresholds, bilateral_map, withdrawal_clear)
        authorized[i] = auth
        if withdrawal_clear:
            withdrawal_seen = True
        elif (withdrawal_seen and bilateral[i]
              and desired_width < previous_requested_width
              and np.max(measured_finger_q[i]) <= desired_width+args.open_width_tolerance_m
              and measured_width[i] < previous_measured_width):
            regrasp_contact[i] = True
            withdrawal_seen = False
            release_distance_baseline = None
        if auth:
            commanded_width = desired_width
        elif not opening:
            commanded_width = desired_width
        previous_measured_width = measured_width[i]
        previous_requested_width = desired_width

    auth_events = np.flatnonzero(authorized & ~np.r_[False, authorized[:-1]])
    events = np.flatnonzero(opening_measured & ~np.r_[False, opening_measured[:-1]])
    clear_events = np.flatnonzero(withdrawal)
    regrasp_cycles = []
    for event in events:
        withdrawn = np.flatnonzero(withdrawal[event+1:])
        if len(withdrawn):
            withdrawn_at = event + 1 + int(withdrawn[0])
            regrasped = np.flatnonzero(regrasp_contact[withdrawn_at+1:])
            if len(regrasped):
                regrasp_cycles.append([int(frames[event]), int(frames[withdrawn_at]),
                                       int(frames[withdrawn_at+1+regrasped[0]])])
    actual_pair = np.linalg.inv(actual_pad) @ actual_object
    target_pair = np.linalg.inv(pad) @ reference
    pair_error = np.linalg.norm(actual_pair[:, :3, 3]-target_pair[:, :3, 3], axis=1)
    np.savez_compressed(out/"multicontact_trace.npz",
        source_frames=frames, physics_substeps=steps, source_fps=fps, playback_fps=playback_fps,
        sim_time_s=np.cumsum(steps)/250, actual_object=actual_object,
        actual_pad=actual_pad, bilateral=bilateral, authorized_release=authorized,
        release_authorization_indices=auth_events, release_event_indices=events,
        measured_release_indices=events, clearance_event_indices=clear_events,
        support_ids=support_ids, withdrawal_clear=withdrawal,
        opening_measured=opening_measured, measured_grip_width=measured_width,
        measured_finger_q=measured_finger_q,
        pad_object_distance_m=pad_object_distance, regrasp_contact=regrasp_contact,
        support_impulse_by_name=np.array([support_impulse[k] for k in supports]),
        support_names=np.array(list(supports)), executed_grip=executed_grip,
        q_actual=q_actual, target_pair=target_pair, pair_position_error=pair_error)
    result = dict(runtime="r1_multicontact", frames=n, physics_substeps=int(steps.sum()),
        source_fps=fps, playback_fps=playback_fps, simulation_seconds=float(steps.sum()/250),
        object_id=object_id, active_supports=sorted(active_supports),
        release_authorization_source_frames=frames[auth_events].tolist(),
        measured_open_source_frames=frames[events].tolist(),
        clearance_source_frames=frames[clear_events].tolist(),
        regrasp_cycles=regrasp_cycles,
        bilateral_contact_frames=int(bilateral.sum()),
        measured_open_count=int(len(events)), clearance_count=int(len(clear_events)),
        max_pair_translation_error_m=float(pair_error.max()))
    (out/"verdict.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

