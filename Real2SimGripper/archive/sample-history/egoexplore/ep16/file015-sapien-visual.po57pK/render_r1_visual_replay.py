"""Render the installed R1 visual meshes and textured bottle for source-indexed replay."""
import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import sapien.core as sapien

from stage0_render import (_build_scene, add_bottle, add_point_cloud, base_pose,
                           build_joint_indices, camera, frame_rgb, pose, rg, tile_label)


# A SAPIEN camera uses +X forward, +Y left and +Z up. RAS uses OpenCV axes.
SAPIEN_TO_OPENCV = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])


def visual_visibility(entity, value):
    visual = entity.find_component_by_type(sapien.render.RenderBodyComponent)
    if visual is not None:
        visual.visibility = value


def title(image, text):
    cv2.rectangle(image, (0, 0), (image.shape[1], 31), (18, 20, 23), -1)
    cv2.putText(image, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .50,
                (244, 244, 244), 1, cv2.LINE_AA)


def mask_center(mask):
    y, x = np.nonzero(mask)
    return np.array([x.mean(), y.mean()]) if len(x) else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--ik-csv", type=Path, required=True)
    p.add_argument("--ras-map", type=Path, required=True)
    p.add_argument("--object-mesh", type=Path, required=True)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--sam3", type=Path, required=True)
    p.add_argument("--track-id", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--all-frames", action="store_true",
                   help="Replay all Stage 0 rows, including frames without reference masks")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--scene-points", type=Path,
                   help="Also create independent 3D and wrist views with the RAS point cloud")
    p.add_argument("--hold", type=int, default=1, help="Repeat each sampled pose for inspection")
    a = p.parse_args()
    cv2.setNumThreads(2)
    with np.load(a.trace, allow_pickle=False) as d:
        trace = dict(d)
    frames = np.asarray(trace["src_frames"], int)
    with a.ik_csv.open() as stream:
        command = list(csv.DictReader(stream))
    if not np.array_equal(frames, [int(row["source_frame"]) for row in command]):
        raise ValueError("IK log and Stage 0 trace source frame IDs differ")
    metadata = json.loads((a.sam3 / "frames.json").read_text())
    if Path(metadata["source"]).resolve() != a.video.resolve():
        raise ValueError("SAM3 and source video differ")
    with (a.sam3 / "tracks.csv").open() as stream:
        mask_file = {int(row["source_frame"]): a.sam3 / row["mask"]
                     for row in csv.DictReader(stream) if int(row["track_id"]) == a.track_id}
    intervals = metadata.get("intervals", [[int(frames[0]), int(frames[-1])]])
    selected = np.flatnonzero(np.any([(frames >= lo) & (frames <= hi) for lo, hi in intervals], axis=0))
    if a.all_frames:
        selected = np.arange(len(frames))
    if a.max_frames is not None:
        selected = selected[: a.max_frames]
    if not len(selected):
        raise ValueError("No source frame in the reviewed intervals")
    if a.hold < 1:
        raise ValueError("--hold must be positive")

    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise ValueError(f"Could not open {a.video}")
    width = a.width
    src_w, src_h = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    height = int(round(width * src_h / src_w / 2) * 2)
    with np.load(a.ras_map, allow_pickle=False) as ras:
        K = ras["K_mean"].astype(float)
        h_map, w_map = ras["rgb"].shape[1:3]
    K[0] *= width / w_map
    K[1] *= height / h_map
    a.out.mkdir(parents=True, exist_ok=True)

    scene, robot = _build_scene()
    background = [actor if isinstance(actor, sapien.Entity) else actor.entity
                  for actor in scene.get_all_actors()]
    bottle = add_bottle(scene, a.object_mesh)
    arm, torso, fingers, left_arm = build_joint_indices(robot)
    links = robot.get_links()
    visible_robot = [link.entity for link in links if link.entity.find_component_by_type(
        sapien.render.RenderBodyComponent) is not None]
    if len(visible_robot) <= 10:
        raise ValueError(f"Expected the entire R1 mesh set, found {len(visible_robot)} links")
    wrist_link = robot.find_link_by_name("right_gripper_link")
    fingers_entities = [robot.find_link_by_name(f"right_gripper_finger_link{i}").entity
                        for i in (1, 2)]
    bottle_id = (bottle if isinstance(bottle, sapien.Entity) else bottle.entity).per_scene_id
    robot_ids = [entity.per_scene_id for entity in visible_robot]
    cam = scene.add_camera("source_camera", width, height, np.deg2rad(60.), .02, 30.)
    cam.set_perspective_parameters(.02, 30., float(K[0, 0]), float(K[1, 1]),
                                   float(K[0, 2]), float(K[1, 2]), float(K[0, 1]))
    cloud = None
    if a.scene_points:
        with np.load(a.scene_points, allow_pickle=False) as points:
            xyz = points["xyz"]
            rgb = np.asarray(points["rgb"], np.float32)
        if rgb.max(initial=0) > 1:
            rgb /= 255
        add_point_cloud(scene, xyz, rgb)
        cloud = next(entity for entity in scene.entities if entity.name == "ras_scene_points")
        cloud_out_of_view = sapien.Pose(p=[0, 0, -200])
        offsets = np.array([[-1.9, -2.2, 1.35], [2.1, -.5, 1.15], [.05, -.04, 3.8]])
        focus = np.zeros(3)
        views = [camera(scene, name, focus, offset) for name, offset in
                 zip(("r1_front", "r1_side", "r1_top"), offsets)]
        views.append(camera(scene, "r1_wrist", focus, [2, -2, 1], fov=88))
        wrist_to_camera = rg.look_at_pose([.005, -.095, .085], [rg.PAD_FWD, 0., -.012]
                                         ).to_transformation_matrix()
    q = robot.get_qpos()
    current = [0]
    stats = []
    samples = []
    with ExitStack() as stack:
        def writer(name):
            return stack.enter_context(imageio.get_writer(
                a.out / name, fps=float(trace["playback_fps"]), macro_block_size=2, quality=8))

        output = writer("source_camera_replay.mp4")
        if cloud is not None:
            world_output = writer("source_and_sapien_four_views.mp4")
            wrist_output = writer("sapien_right_wrist.mp4")
        for i in selected:
            f = int(frames[i])
            source = cv2.resize(frame_rgb(cap, f, current), (width, height), interpolation=cv2.INTER_AREA)
            robot.set_root_pose(base_pose(*trace["base_se2"][i]))
            q[left_arm] = rg.R1_LEFT_START
            q[arm] = [float(command[i][f"right_arm_joint_{j}_rad"]) for j in range(1, 7)]
            q[torso] = [float(command[i][f"torso_joint_{j}_rad"]) for j in range(1, 5)]
            q[fingers] = trace["grip"][i]
            robot.set_qpos(q)
            bottle.set_pose(pose(trace["T_world_object"][i]))
            camera_pose = trace["T_world_source_camera"][i].copy()
            camera_pose[:3, :3] = camera_pose[:3, :3] @ SAPIEN_TO_OPENCV
            cam.entity.set_pose(pose(camera_pose))
            for actor in background:
                visual_visibility(actor, 0.0)
            if cloud is not None:
                cloud.set_pose(cloud_out_of_view)

            # Compute the bottle silhouette without self-occlusion by the candidate robot.
            for entity in visible_robot:
                visual_visibility(entity, 0.0)
            scene.update_render()
            cam.take_picture()
            bottle_only = cam.get_picture("Segmentation")[:, :, 1] == bottle_id
            for entity in visible_robot:
                visual_visibility(entity, 1.0)
            scene.update_render()
            cam.take_picture()
            seg = cam.get_picture("Segmentation")[:, :, 1]
            visible_object = seg == bottle_id
            visible_arm = np.isin(seg, robot_ids)
            render = np.uint8(255 * np.clip(cam.get_picture("Color")[:, :, :3], 0, 1))
            panel = source.copy()
            panel[visible_arm] = .12 * panel[visible_arm] + .88 * render[visible_arm]
            panel[visible_object] = .08 * panel[visible_object] + .92 * render[visible_object]
            finger_pixels = []
            for entity, tint in zip(fingers_entities, ([255, 177, 73], [78, 236, 211])):
                mask = seg == entity.per_scene_id
                finger_pixels.append(int(mask.sum()))
                panel[mask] = .47 * render[mask] + .53 * np.asarray(tint)
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(panel, contours, -1, tuple(tint), 1)
            obs = None
            if f in mask_file:
                obs = cv2.imread(str(mask_file[f]), cv2.IMREAD_GRAYSCALE)
                if obs is None:
                    raise ValueError(f"Missing source mask F{f}")
                obs = cv2.resize(obs, (width, height), interpolation=cv2.INTER_NEAREST) > 0
            intersection = np.count_nonzero(bottle_only & obs) if obs is not None else None
            union = np.count_nonzero(bottle_only | obs) if obs is not None else None
            predicted_center, observed_center = mask_center(bottle_only), mask_center(obs) if obs is not None else None
            iou = intersection / union if union else None
            px_error = float(np.linalg.norm(predicted_center - observed_center)) if predicted_center is not None and observed_center is not None else None
            row = dict(source_frame=f, native_bottle_pixels=int(bottle_only.sum()),
                       visible_bottle_pixels=int(visible_object.sum()), r1_visible_pixels=int(visible_arm.sum()),
                       finger1_visible_pixels=finger_pixels[0], finger2_visible_pixels=finger_pixels[1],
                       r1_visible_links=int(np.isin(robot_ids, np.unique(seg)).sum()),
                       sam3_observed=bool(obs is not None), bottle_mask_iou=iou, bottle_center_error_px=px_error)
            stats.append(row)
            title(source, f"Source F{f}  |  {f/float(trace['video_fps']):.2f}s")
            text = f"SAPIEN R1 meshes + textured bottle | F{f}"
            if iou is not None:
                text += f" | bottle IoU {iou:.2f}"
            title(panel, text)
            comparison = np.hstack([source, panel])
            for _ in range(a.hold):
                output.append_data(comparison)
            if iou is not None and np.count_nonzero(visible_object) > 20:
                samples.append((iou, f, comparison))
            if cloud is not None:
                for actor in background:
                    visual_visibility(actor, 1.0)
                cloud.set_pose(sapien.Pose())
                focus = np.r_[.5 * (trace["base_se2"][i, :2] + trace["T_world_object"][i, :2, 3]), .85]
                for view, offset in zip(views, offsets):
                    view.entity.set_pose(rg.look_at_pose(focus + offset, focus))
                views[-1].entity.set_pose(pose(wrist_link.entity.get_pose().to_transformation_matrix() @ wrist_to_camera))
                scene.update_render()
                images = []
                names = ("SAPIEN / scene + R1", "SAPIEN / R1 and bottle only", "SAPIEN / overhead",
                         "SAPIEN / right wrist")
                for k, (view, name) in enumerate(zip(views, names)):
                    if k in (1, 2):
                        cloud.set_pose(cloud_out_of_view if k == 1 else sapien.Pose())
                        scene.update_render()
                    view.take_picture()
                    im = np.uint8(255 * np.clip(view.get_picture("Color")[:, :, :3], 0, 1))
                    images.append(tile_label(im, f"{name} | F{f}"))
                left = np.zeros((720, 640, 3), np.uint8)
                left[180:540] = cv2.resize(source, (640, 360), interpolation=cv2.INTER_AREA)
                cv2.putText(left, "R1 kinematic replay", (20, 52), cv2.FONT_HERSHEY_SIMPLEX,
                            .9, (245, 245, 245), 1, cv2.LINE_AA)
                cv2.putText(left, "RAS point cloud + SAM3D bottle", (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, .62, (245, 245, 245), 1, cv2.LINE_AA)
                world_frame = np.hstack([left, np.vstack([np.hstack(images[:2]), np.hstack(images[2:])])])
                if a.hold > 1:
                    cv2.imwrite(str(a.out / f"full_r1_F{f}.jpg"), cv2.cvtColor(world_frame, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(a.out / f"source_r1_F{f}.jpg"), cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
                for _ in range(a.hold):
                    world_output.append_data(world_frame)
                    wrist_output.append_data(images[-1])
    cap.release()
    if max(row["native_bottle_pixels"] for row in stats) == 0:
        raise RuntimeError("Native bottle never rendered in the source camera")
    with (a.out / "source_reprojection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    for tag, key in (("high_overlap", max), ("low_overlap", min)):
        if samples:
            _, f, image = key(samples, key=lambda s: s[0])
            cv2.imwrite(str(a.out / f"{tag}_F{f}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    ious = [row["bottle_mask_iou"] for row in stats if row["bottle_mask_iou"] is not None]
    errors = [row["bottle_center_error_px"] for row in stats if row["bottle_center_error_px"] is not None]
    report = dict(frame_count=len(stats), observed_count=len(ious),
                  bottle_visible_frames=sum(row["visible_bottle_pixels"] > 0 for row in stats),
                  r1_visible_frames=sum(row["r1_visible_pixels"] > 0 for row in stats),
                  both_right_fingers_visible_frames=sum(row["finger1_visible_pixels"] > 0
                                                        and row["finger2_visible_pixels"] > 0 for row in stats),
                  urdf_links_with_visuals=len(visible_robot),
                  presentation_frames_per_source_frame=a.hold,
                  median_iou=float(np.median(ious)) if ious else None,
                  median_center_error_px=float(np.median(errors)) if errors else None,
                  p95_center_error_px=float(np.quantile(errors, .95)) if errors else None,
                  pixel_canvas=[width, height], source_frame_ids=[row["source_frame"] for row in stats],
                  camera_model="Stage 0 interpolated RAS world pose and RAS mean pinhole intrinsics",
                  object_geometry="textured SAM3D GLB; segmentation measured without virtual gripper occlusion",
                  rendered_robot="entire installed R1 URDF visual mesh set, posed from input joints",
                  motion="kinematic; no physics stepping in this renderer")
    (a.out / "source_reprojection.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k: v for k, v in report.items() if k != "source_frame_ids"}, indent=2))


if __name__ == "__main__":
    main()
