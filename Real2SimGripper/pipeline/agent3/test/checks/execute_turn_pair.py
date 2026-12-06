"""R1 diagnostic: follow supplied synthetic hand targets with measured, contact-gated drives."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
import sapien.core as sapien
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [
    str(ROOT / "pipeline/agent3/stage0"),
    str(ROOT / "pipeline/shared"),
    str(ROOT / "pipeline/agent3/stage2"),
]
from hand_landmark_retarget import fingertip_grasp_reference
from cb_large_range_sim import _build_scene, rg
from r1_head_view import HEAD_FOV_Y
from replay_multicontact import add_object, add_supports, resolved_supports


def plan(robot, pads, bases):
    """Continuous physical-arm IK in the measured robot base frame."""
    model = pin.buildModelFromUrdf(
        str(ROOT / "third_party/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf")
    )
    data = model.createData()
    joint_names = [j.get_name() for j in robot.get_active_joints()]
    names = list(model.names)[1:]
    selected = [
        i
        for i, n in enumerate(names)
        if n.startswith(("torso_joint", "right_arm_joint"))
    ]
    arm = [joint_names.index(names[i]) for i in selected]
    frame = model.getFrameId("right_gripper_link")
    q = pin.neutral(model)
    start = np.zeros(len(joint_names))
    for i, name in enumerate(joint_names):
        if name.startswith("left_gripper_finger_joint"):
            start[i] = rg.GRIP_OPEN_Q
        if name.startswith("left_arm_joint"):
            start[i] = dict(
                zip([f"left_arm_joint{k + 1}" for k in range(6)], rg.R1_LEFT_START)
            )[name]
    x = np.clip(
        q[selected],
        model.lowerPositionLimit[selected] + 1e-6,
        model.upperPositionLimit[selected] - 1e-6,
    )
    trajectory, errors = [], []
    for i, (pad, base) in enumerate(zip(pads, bases, strict=True)):
        world = pin.SE3(
            Rotation.from_euler("z", base[2]).as_matrix(), np.r_[base[:2], 0.0]
        )
        goal = world.inverse() * pin.SE3(pad[:3, :3], pad[:3, 3])
        seed = x.copy()

        def residual(state):
            q[selected] = state
            pin.framesForwardKinematics(model, data, q)
            tip = data.oMf[frame]
            position = (
                tip.translation + rg.PAD_FWD * tip.rotation[:, 0] - goal.translation
            )
            rotation = pin.log3(goal.rotation.T @ tip.rotation)
            return np.r_[position, 0.2 * rotation, 0.0002 * (state - seed)]

        x = least_squares(
            residual,
            seed,
            bounds=(
                model.lowerPositionLimit[selected],
                model.upperPositionLimit[selected],
            ),
            max_nfev=100,
        ).x
        errors.append(np.linalg.norm(residual(x)[:3]))
        target = start.copy()
        target[arm] = x
        for k, name in enumerate(
            ("planar_joint_x", "planar_joint_y", "planar_joint_yaw")
        ):
            target[joint_names.index(name)] = base[k]
        trajectory.append(target)
    return np.stack(trajectory), np.array(errors)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(geometry, hand_file, out, replay=None):
    if (out / "trace.npz").exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(geometry.read_text())
    used_assets = {
        data[key]
        for data in [*meta["objects"].values(), *meta["supports"].values()]
        for key in ("mesh", "collision_mesh", "visual_mesh", "texture")
        if data.get(key)
    }
    asset_hashes = {key: digest(geometry.parent / key) for key in sorted(used_assets)}
    asset_sha = hashlib.sha256(
        json.dumps(asset_hashes, sort_keys=True).encode()
    ).hexdigest()
    with np.load(hand_file, allow_pickle=False) as h:
        if "thumb_tip" in h:
            pads, aperture = fingertip_grasp_reference(h)
            hand_input = "synthetic_right_hand_landmarks"
        else:
            pads, aperture = h["T_world_pad"], h["grip_aperture_m"].reshape(-1)
            hand_input = "authored_pad_pose"
        reference = h["T_world_object"]
        bases = h["base_reference_se2"].copy()
        phases = h["phase"].astype(str)
        fps = float(h["video_fps"])
    bases[:, 2] = np.unwrap(bases[:, 2])
    scene, robot = _build_scene(planar_base=True)
    robot.set_root_pose(sapien.Pose())
    material = scene.create_physical_material(1.0, 0.9, 0.0)
    add_supports(
        scene,
        resolved_supports(geometry.parent, meta["supports"]),
        material,
        meta.get("support_height_m", 0.045),
    )
    (oid,) = meta["objects"]
    cup = add_object(
        scene, geometry.parent, oid, meta["objects"][oid], reference[0], material
    )
    joints = robot.get_active_joints()
    names = [j.get_name() for j in joints]
    fingers = [names.index(f"right_gripper_finger_joint{k}") for k in (1, 2)]
    finger_links = [f"right_gripper_finger_link{k}" for k in (1, 2)]
    link_names = {l.get_name() for l in robot.get_links()}
    for j in joints:
        name = j.get_name()
        if "finger" in name:
            j.set_drive_property(4000.0, 120.0, force_limit=28.0)
        elif name.startswith("planar"):
            j.set_drive_property(35000.0, 3000.0, force_limit=5000.0)
        else:
            j.set_drive_property(2400.0, 150.0)
    for link in robot.get_links():
        if link.get_name() in finger_links:
            for shape in link.get_collision_shapes():
                shape.set_physical_material(material)
    nominal_steps = max(1, round(250 / fps))
    # Slow hand input uniformly enough for a contact trial; time is measured in physical substeps.
    steps = max(25, nominal_steps)
    if replay:
        with np.load(replay) as previous:
            if (
                str(previous["hand_sha256"]) != digest(hand_file)
                or str(previous["geometry_sha256"]) != digest(geometry)
                or str(previous["asset_sha256"]) != asset_sha
            ):
                raise ValueError("Replay inputs differ from the saved episode")
            commands = previous["actions"].copy()
            indices = previous["source_row"].copy()
            steps = int(previous["substeps"])
            ik_error = previous["nominal_ik_error_m"]
    else:
        qpath, ik_error = plan(robot, pads, bases)
        # Each R1 finger collision pad extends inward from its URDF joint origin.
        qpath[:, fingers] = np.clip((aperture[:, None] + 0.003094) / 2, 0, 0.05)
        indices = list(range(len(pads))) + [len(pads) - 1] * int(
            np.ceil(1.3 * 250 / steps)
        )
        commands = qpath[indices].copy()
    robot.set_qpos(commands[0])
    robot.set_qvel(np.zeros(len(joints)))
    states = []
    poses = []
    actions = []
    rows = []
    statuses = []
    pad_poses = []
    left_poses = []
    velocities = []
    camera_poses = []
    phase_events = {}
    image_writers = {}
    last = commands[0].copy()
    sim_steps = 0
    initial_q = robot.get_qpos().copy()
    first, final = (
        min(
            meta["supports"],
            key=lambda n: np.linalg.norm(
                np.asarray(meta["supports"][n]["center"])[:2] - pos[:2, 3]
            ),
        )
        for pos in (reference[0], reference[-1])
    )
    if first == final:
        raise ValueError("Expected distinct source and target supports")
    mass = meta["objects"][oid]["mass_kg"]
    bilateral_count = rear_count = 0
    held = False
    lifted = False
    release_seen = False
    start_z = reference[0, 2, 3]
    camera = scene.add_camera("overview", 640, 400, np.deg2rad(50), 0.01, 20.0)
    center = np.mean([s["center"] for s in meta["supports"].values()], axis=0)
    camera.set_entity_pose(
        rg.look_at_pose(center + [2.05, -0.85, 1.15], center + [0, 0, 0.04])
    )
    from PIL import Image, ImageDraw

    optical_mount = sapien.Pose([0, 0, 0], [0.5, 0.5, -0.5, 0.5])
    head = scene.add_mounted_camera(
        "head",
        robot.find_link_by_name("zed_link").entity,
        optical_mount,
        320,
        180,
        HEAD_FOV_Y,
        0.001,
        30,
    )
    head.set_fovx(np.deg2rad(100.83704311108994))
    head.set_fovy(HEAD_FOV_Y)
    pitch = sapien.Pose()
    pitch.set_rpy([np.deg2rad(-10.0), 0.0, 0.0])
    wrist_link = robot.find_link_by_name("right_realsense_link")
    wrist = scene.add_mounted_camera(
        "right_wrist",
        wrist_link.entity,
        pitch * optical_mount,
        320,
        240,
        np.deg2rad(44.5846756133851),
        0.001,
        30,
    )
    wrist.set_fovx(np.deg2rad(55.702802294064554))
    wrist.set_fovy(np.deg2rad(44.5846756133851))
    mask_counts = []
    cameras = {"head": head, "right_wrist": wrist, "overview": camera}
    import cv2

    for name, cam in cameras.items():
        image_writers[name] = cv2.VideoWriter(
            str(out / (name + ".mp4")),
            cv2.VideoWriter_fourcc(*"mp4v"),
            250 / steps,
            (cam.width, cam.height),
        )
        if not image_writers[name].isOpened():
            raise RuntimeError(f"Failed opening {name} video")
    links = {
        side: robot.find_link_by_name(side + "_gripper_link")
        for side in ("left", "right")
    }

    def pixel(camera, point):
        cam = camera.get_global_pose().to_transformation_matrix()
        forward, left, up = cam[:3, :3].T @ (point - cam[:3, 3])
        uv = camera.get_intrinsic_matrix() @ np.array([-left, -up, forward])
        return tuple((uv[:2] / uv[2]).astype(int)) if forward > 0 else None

    def pad_pose(link):
        t = link.entity.get_pose().to_transformation_matrix().copy()
        t[:3, 3] += rg.PAD_FWD * t[:3, 0]
        return t

    imgs = []
    max_turn_slip = 0.0
    anchor = None
    turn_lost = 0
    opening_position = None
    open_measured = False
    self_contacts = set()
    self_steps = 0
    for num, (idx, command) in enumerate(zip(indices, commands)):
        command = command.copy()
        wants_turn = abs(bases[idx, 2] - bases[0, 2]) > np.deg2rad(2)
        if replay is None:
            if wants_turn and not lifted:
                break
            if (
                lifted
                and not release_seen
                and np.any(command[fingers] > last[fingers] + 1e-7)
            ):
                if rear_count < 3:
                    command[fingers] = last[fingers]
                else:
                    release_seen = True
                    phase_events["rear_load_authorized_row"] = num
        if (
            lifted
            and opening_position is None
            and np.any(command[fingers] > last[fingers] + 1e-7)
        ):
            opening_position = robot.get_qpos()[fingers].copy()
            phase_events["opening_command_row"] = num
            phase_events["rear_loaded_before_open"] = bool(rear_count >= 3)
        loads = np.zeros(4)
        both = rear_only = hits = 0
        for k in range(steps):
            u = (k + 1) / steps
            drive = last + (command - last) * (u * u * (3 - 2 * u))
            for j, v in zip(joints, drive):
                j.set_drive_target(float(v))
            robot.set_qf(
                robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
            )
            scene.step()
            sim_steps += 1
            per = np.zeros(4)
            robot_touch = False
            self_hit = False
            for c in scene.get_contacts():
                pairs = [body.entity.name for body in c.bodies]
                impulses = np.asarray([point.impulse for point in c.points])
                if not impulses.size:
                    continue
                if oid in pairs:
                    other = pairs[1 - pairs.index(oid)]
                    robot_touch |= (
                        other in link_names and np.linalg.norm(impulses) > 1e-6
                    )
                    for j, target in enumerate([*finger_links, first, final]):
                        if other == target:
                            per[j] += (
                                np.linalg.norm(impulses, axis=1).sum()
                                if j < 2
                                else np.abs(impulses[:, 2]).sum()
                            )
                elif (
                    (first in pairs or final in pairs)
                    and any(n in link_names for n in pairs)
                    and np.linalg.norm(impulses) > 1e-6
                ):
                    hits += 1
                elif (
                    pairs[0] != pairs[1]
                    and all(n in link_names for n in pairs)
                    and np.linalg.norm(impulses) > 1e-6
                ):
                    self_contacts.add(tuple(sorted(pairs)))
                    self_hit = True
            self_steps += int(self_hit)
            loads += per
            bil = bool(np.all(per[:2] > 1e-6))
            both += bil
            bilateral_count = bilateral_count + 1 if bil else 0
            rear_count = rear_count + 1 if per[3] >= 0.25 * mass * 9.81 / 250 else 0
            rear_only += int(not robot_touch and per[3] >= 0.25 * mass * 9.81 / 250)
            held |= bilateral_count >= 5
            pose = cup.get_pose().to_transformation_matrix()
            lifted |= held and bil and pose[2, 3] - start_z >= 0.05 and per[2] < 1e-6
        last = command
        state = robot.get_qpos().copy()
        right = pad_pose(links["right"])
        pad_poses.append(right)
        left_poses.append(pad_pose(links["left"]))
        velocities.append(robot.get_qvel().copy())
        if held:
            phase_events.setdefault("bilateral_confirmed_row", num)
        if lifted:
            phase_events.setdefault("real_lift_row", num)
        if (
            opening_position is not None
            and np.max(state[fingers] - opening_position) > 0.001
        ):
            open_measured = True
            phase_events.setdefault("measured_open_row", num)
        if wants_turn and abs(bases[idx, 2] - bases[-1, 2]) > np.deg2rad(2):
            phase_events.setdefault("turn_start_row", num)
            rel = np.linalg.solve(right, pose)
            if anchor is None:
                anchor = rel
            max_turn_slip = max(
                max_turn_slip, float(np.linalg.norm(rel[:3, 3] - anchor[:3, 3]) * 1000)
            )
            turn_lost += int(both == 0)
        actions.append(command)
        states.append(state)
        poses.append(pose)
        rows.append(idx)
        statuses.append([sim_steps / 250, both, rear_only, *loads, hits])
        scene.update_render()
        view_poses = []
        counts = []
        for name, cam in cameras.items():
            cam.take_picture()
            frame = np.uint8(np.clip(cam.get_picture("Color")[:, :, :3], 0, 1) * 255)
            image_writers[name].write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            counts.append(
                int(
                    (cam.get_picture("Segmentation")[:, :, 1] == cup.per_scene_id).sum()
                )
            )
            view_poses.append(cam.get_global_pose().to_transformation_matrix().copy())
            if name == "overview":
                rgb = frame
        camera_poses.append(view_poses)
        mask_counts.append(counts)
        if num % 3 == 0 or num == len(indices) - 1:
            im = Image.fromarray(rgb)
            draw = ImageDraw.Draw(im)
            for label, point, color in (
                ("1 PICK", reference[0, :3, 3], "#1469bc"),
                ("2 PLACE", reference[-1, :3, 3], "#c56d14"),
            ):
                px = pixel(camera, point)
                if px:
                    x, y = px
                    draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=color, width=2)
                    draw.text(
                        (x + 9, y + 6),
                        label,
                        fill=color,
                        stroke_width=1,
                        stroke_fill="white",
                    )
            draw.text(
                (8, 8),
                f"R1 physics | {phases[idx]} | t={sim_steps / 250:.2f}s",
                fill="#111111",
                stroke_width=1,
                stroke_fill="white",
            )
            imgs.append(im)
    for writer in image_writers.values():
        writer.release()
    poses = np.asarray(poses)
    st = np.asarray(statuses)
    states = np.asarray(states)
    actions = np.asarray(actions)
    if not len(poses):
        raise ValueError("No executed control rows")
    pure = st[:, 2] == steps
    window = int(np.ceil(250 / steps))
    span = None
    if len(pure) >= window and pure[-window:].all():
        xyz = poses[-window:, :3, 3]
        span = float(np.linalg.norm(xyz.max(0) - xyz.min(0)) * 1000)
    yaw_idx = names.index("planar_joint_yaw")
    result = dict(
        profile="synthetic-hand-driven R1 diagnostic",
        physics_dt_s=1 / 250,
        substeps=steps,
        initial_support=first,
        final_support=final,
        phase_events=phase_events,
        measured_open=bool(open_measured),
        turn_slip_max_mm=max_turn_slip,
        turn_rows_without_bilateral=turn_lost,
        final_tilt_deg=float(
            np.rad2deg(np.arccos(np.clip(poses[-1, 2, 2], -1.0, 1.0)))
        ),
        robot_self_contact_substeps=self_steps,
        self_contact_pairs=sorted(self_contacts),
        final_xy_error_mm=float(
            np.linalg.norm(poses[-1, :2, 3] - reference[-1, :2, 3]) * 1000
        ),
        held=bool(held),
        lifted_50mm=bool(lifted),
        actual_yaw_change_deg=float(
            np.rad2deg(states[-1, yaw_idx] - states[0, yaw_idx])
        ),
        last_phase=str(phases[rows[-1]]),
        last_source_row=int(rows[-1]),
        rear_independent_s=float(
            (len(pure) - 1 - max(np.flatnonzero(~pure), default=-1)) * steps / 250
        ),
        last_1s_position_span_mm=span,
        max_ik_position_error_mm=float(max(ik_error) * 1000),
        robot_support_collision_substeps=int(st[:, -1].sum()),
        hand_sha256=digest(hand_file),
        geometry_sha256=digest(geometry),
    )
    result["physical_pass"] = bool(
        held
        and lifted
        and abs(result["actual_yaw_change_deg"]) >= 175
        and result["rear_independent_s"] >= 1.0
        and span is not None
        and span <= 3
        and result["final_tilt_deg"] <= 5
        and result["final_xy_error_mm"] <= 40
        and open_measured
        and phase_events.get("rear_loaded_before_open", False)
        and turn_lost == 0
        and result["robot_support_collision_substeps"] == 0
        and self_steps == 0
    )
    result.update(
        hand_input=hand_input,
        assets_sha256=asset_hashes,
        asset_sha256=asset_sha,
        mode="replay_saved_commands" if replay else "solve_from_hand_targets",
        replay_parent_trace_sha256=(digest(replay) if replay else None),
    )
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        out / "trace.npz",
        asset_sha256=asset_sha,
        nominal_ik_error_m=ik_error,
        source_row=rows,
        actions=actions,
        q_actual=states,
        T_world_object=poses,
        timing_and_contact=st,
        qvel=velocities,
        T_world_pad=pad_poses,
        T_world_left_pad=left_poses,
        initial_q=initial_q,
        initial_object=reference[0],
        object_pixels=mask_counts,
        cameras=list(cameras),
        T_world_camera=camera_poses,
        camera_K=[c.get_intrinsic_matrix() for c in cameras.values()],
        camera_wh=[[c.width, c.height] for c in cameras.values()],
        phase=phases[rows],
        joint_names=names,
        substeps=steps,
        hand_sha256=digest(hand_file),
        geometry_sha256=digest(geometry),
    )
    with (out / "frames.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "source_row",
                "phase",
                "sim_s",
                "bilateral_steps",
                "rear_only_steps",
                "left_pad_Ns",
                "right_pad_Ns",
                "front_Ns",
                "rear_Ns",
                "robot_support_collision_steps",
            ]
        )
        for i, v in zip(rows, st):
            w.writerow([i, phases[i], *v])
    imgs[0].save(
        out / "replay.gif", save_all=True, append_images=imgs[1:], duration=120, loop=0
    )
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("geometry", "hand", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--replay", type=Path)
    a = p.parse_args()
    run(a.geometry, a.hand, a.out, a.replay)
