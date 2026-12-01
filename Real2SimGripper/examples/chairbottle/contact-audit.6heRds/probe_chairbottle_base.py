"""Track the Chairbottle corridor in SAPIEN with the R1 planar base drives."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "examples/456483158-mobile-grasp/scene_agile"))
    from replay_paired_scene import build_scene, rg

    attempt = args.repo / "examples/chairbottle/chair-full-luna-20261116-route-b"
    route = json.loads((attempt / "corridor_preflight_polygon.json").read_text())
    package = attempt / "package"
    supports = json.loads((package / "geometry.json").read_text())["supports"]
    xy = np.array([[1.3, .97], *route["path_fixed_yaw_270_points_m"],
                   [.8465444450153005, .252193293382574]])
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    scene, robot, _ = build_scene(supports, planar_base=True, scene_meshes=package / "scene_assets")
    dt = scene.get_timestep()
    joints = robot.get_active_joints()
    indices = {joint.get_name(): i for i, joint in enumerate(joints)}
    base = [indices[name] for name in ("planar_joint_x", "planar_joint_y", "planar_joint_yaw")]
    qpos = robot.get_qpos()
    qpos[base] = [*xy[0], np.deg2rad(270.)]
    qpos[[indices[f"left_arm_joint{i}"] for i in range(1, 7)]] = rg.R1_LEFT_START
    qpos[[indices[f"{side}_gripper_finger_joint{i}"] for side in ("left", "right") for i in (1, 2)]] = .045
    robot.set_root_pose(sapien.Pose())
    robot.set_qpos(qpos)
    for i, joint in enumerate(joints):
        if i in base:
            joint.set_drive_property(stiffness=35000., damping=3000., force_limit=5000.)
        else:
            joint.set_drive_property(stiffness=2400., damping=150.)
        joint.set_drive_target(float(qpos[i]))

    # Stretch the command in time without rounding corners off the checked path.
    steps = round(length[-1] / (.24 * dt))
    u = np.linspace(0., 1., steps + 1)
    distance = length[-1] * (3 * u**2 - 2 * u**3)
    motion = np.c_[np.interp(distance, length, xy[:, 0]),
                   np.interp(distance, length, xy[:, 1]), np.full(len(u), np.deg2rad(270.))]
    u_turn = np.linspace(0., 1., round(3. / dt) + 1)[1:]
    turn = np.c_[np.tile(xy[-1], (len(u_turn), 1)), np.deg2rad(270. - 90. * (3 * u_turn**2 - 2 * u_turn**3))]
    targets = np.vstack((motion, turn, np.tile(turn[-1], (round(.5 / dt), 1))))

    args.output.mkdir(parents=True, exist_ok=False)
    robot_names = {link.entity.get_name() for link in robot.get_links()}
    collisions = {}
    actual = np.empty_like(targets)
    previous = targets[0]
    for step, target in enumerate(targets):
        for j, value, speed in zip(base, target, (target - previous) / dt):
            joints[j].set_drive_target(float(value))
            joints[j].set_drive_velocity_target(float(speed))
        rg.step_sim(scene, robot)
        actual[step] = robot.get_qpos()[base]
        for contact in scene.get_contacts():
            a, b = [body.get_entity().get_name() for body in contact.bodies]
            if b in robot_names:
                a, b = b, a
            if a in robot_names and b in supports:
                load = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
                if load > 1e-6:
                    collisions.setdefault(step, []).append([a, b, load])
        previous = target

    with (args.output / "base_steps.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "x_target_m", "y_target_m", "yaw_target_rad",
                         "x_actual_m", "y_actual_m", "yaw_actual_rad", "furniture_contact"])
        writer.writerows([i, *target, *measured, i in collisions]
                         for i, (target, measured) in enumerate(zip(targets, actual, strict=True)))
    result = dict(scope="SAPIEN planar drive, parked arms, no payload", dt_s=dt,
                  steps=len(targets), path_m=float(length[-1]),
                  tracking_peak_mm=float(1000 * np.linalg.norm(actual[:, :2] - targets[:, :2], axis=1).max()),
                  final_xy_error_mm=float(1000 * np.linalg.norm(actual[-1, :2] - xy[-1])),
                  final_yaw_error_deg=float(np.rad2deg(abs(actual[-1, 2] - targets[-1, 2]))),
                  furniture_contact_steps=len(collisions),
                  first_furniture_contact=None if not collisions else next(iter(collisions.items())))
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
