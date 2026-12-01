"""Render a source-indexed R1 IK plan with its original video and a virtual right wrist."""
import argparse
import csv
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

from plan_file015_ik import JOINT_NAMES, csv_names, robot_context
from prepare_file015_targets import arrays


def annotate(image, label):
    cv2.rectangle(image, (0, 0), (image.shape[1], 33), (21, 22, 27), -1)
    cv2.putText(image, label, (9, 23), cv2.FONT_HERSHEY_SIMPLEX, .52,
                (248, 248, 248), 1, cv2.LINE_AA)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("points", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--label", default="R1 IK plan")
    args = parser.parse_args()
    import sapien.core as sapien

    trace = arrays(args.plan / "planned_trace.npz")
    with (args.plan / "ik.csv").open() as f:
        rows = list(csv.DictReader(f))
    frames = trace["src_frames"]
    if not np.array_equal(frames, [int(r["source_frame"]) for r in rows]):
        raise ValueError("The video trace and joint plan have different source IDs")
    scene, robot, _, rg = robot_context(args.repo, args.urdf)
    scene_points = arrays(args.points)
    xyz = np.asarray(scene_points["xyz"], np.float32)
    colors = np.asarray(scene_points["rgb"], np.float32)
    if colors.max(initial=0) > 1:
        colors /= 255
    cloud = sapien.render.RenderPointCloudComponent()
    cloud.set_vertices(np.ascontiguousarray(xyz))
    cloud.set_attribute("color", np.column_stack([colors, np.ones(len(xyz), np.float32)]))
    cloud.set_attribute("scale", np.full((len(xyz), 1), .0225, np.float32))
    room = sapien.Entity()
    room.add_component(cloud)
    scene.add_entity(room)
    invisible = sapien.Pose(p=[0, 0, -200])
    builder = scene.create_actor_builder()
    builder.add_visual_from_file(str(args.mesh))
    bottle = builder.build_kinematic(name="observed_bottle")
    joints = {j.get_name(): i for i, j in enumerate(robot.get_active_joints())}
    arm = [joints[key] for key in JOINT_NAMES]
    fingers = [joints[f"right_gripper_finger_joint{i}"] for i in (1, 2)]
    wrist_link = robot.find_link_by_name("right_gripper_link")
    wrist_pose = rg.look_at_pose([.005, -.095, .085], [rg.PAD_FWD, 0, -.012]).to_transformation_matrix()
    q = robot.get_qpos()
    q[[joints[f"left_arm_joint{i}"] for i in range(1, 7)]] = rg.R1_LEFT_START
    q[[joints[f"left_gripper_finger_joint{i}"] for i in (1, 2)]] = .045
    labels = ["Scene / RAS points", "R1 and bottle", "Overhead", "Right wrist"]
    views = [scene.add_camera(str(i), 480, 360, np.deg2rad(88 if i == 3 else 55), .02, 100.)
             for i in range(4)]
    cv2.setNumThreads(2)
    video = cv2.VideoCapture(str(args.video))
    if not video.isOpened() or frames.min() < 0 or frames.max() >= video.get(cv2.CAP_PROP_FRAME_COUNT):
        raise ValueError("Video does not cover all of the requested original frames")
    fps = float(trace["video_fps"])
    if not np.isclose(video.get(cv2.CAP_PROP_FPS), fps, rtol=.001):
        raise ValueError("Video frequency differs from the trajectory source")
    current = 0
    combined_path = args.plan / "source_and_sim.mp4"
    wrist_path = args.plan / "right_wrist.mp4"
    with imageio.get_writer(combined_path, fps=fps, macro_block_size=2, quality=8) as overview, \
         imageio.get_writer(wrist_path, fps=fps, macro_block_size=2, quality=8) as wrist:
        for i, f in enumerate(frames):
            while current <= f:
                ok, rgb = video.read()
                if not ok:
                    raise ValueError(f"Video decode stopped before exact frame {f}")
                current += 1
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            x, y, yaw = trace["base_se2"][i]
            robot.set_root_pose(sapien.Pose(p=[x, y, 0.], q=[np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]))
            q[arm] = [float(rows[i][key]) for key in csv_names()]
            q[fingers] = trace["grip"][i]
            robot.set_qpos(q)
            T = trace["T_world_object"][i]
            bottle.set_pose(sapien.Pose(p=T[:3, 3], q=Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]))
            center = np.r_[.5 * (T[:2, 3] + [x, y]), .85]
            for cam, offset in zip(views, [[-1.9, -2.2, 1.35], [2.1, -.5, 1.15], [.05, -.04, 3.8]]):
                cam.entity.set_pose(rg.look_at_pose(center + offset, center))
            hand = wrist_link.entity.get_pose().to_transformation_matrix()
            views[-1].entity.set_pose(sapien.Pose(hand @ wrist_pose))
            panels = []
            for k, (cam, caption) in enumerate(zip(views, labels)):
                room.set_pose(invisible if k == 1 else sapien.Pose())
                scene.update_render()
                cam.take_picture()
                rendered = np.uint8(255 * np.clip(cam.get_picture("Color")[:, :, :3], 0, 1))
                panels.append(annotate(rendered, f"{caption}  |  F{f}"))
            source = np.zeros((720, 640, 3), np.uint8)
            source[180:540] = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
            annotate(source, f"{args.label}  |  KINEMATIC  |  Source F{f}")
            overview.append_data(np.hstack([source, np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])]))
            wrist.append_data(panels[-1])
    video.release()
    print(f"{len(frames)} exact source frames at {fps:g} Hz  {combined_path}  {wrist_path}")


if __name__ == "__main__":
    main()
