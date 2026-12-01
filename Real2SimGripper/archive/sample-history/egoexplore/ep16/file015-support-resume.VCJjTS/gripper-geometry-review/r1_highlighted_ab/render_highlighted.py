"""Render the frozen Stage 0 geometry into the matching original camera frames."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import sapien.core as sapien

from stage0_render import _build_scene, add_bottle, base_pose, build_joint_indices, frame_rgb, pose, rg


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

    cap = cv2.VideoCapture(str(a.video))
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
    for actor in scene.get_all_actors():
        visual_visibility(actor if isinstance(actor, sapien.Entity) else actor.entity, 0.0)
    bottle = add_bottle(scene, a.object_mesh)
    arm, torso, fingers, left = build_joint_indices(robot)
    links = robot.get_links()
    visible_robot = [link.entity for link in links if "right_gripper" in link.get_name()
                     or link.get_name().startswith("right_arm_link6")]
    if len(visible_robot) < 3:
        raise ValueError("Right gripper or finger visual links are missing")
    for link in links:
        visual_visibility(link.entity, 0.0)
    for entity in visible_robot:
        visual_visibility(entity, 1.0)
    bottle_id = (bottle if isinstance(bottle, sapien.Entity) else bottle.entity).per_scene_id
    robot_ids = [entity.per_scene_id for entity in visible_robot]
    cam = scene.add_camera("source_camera", width, height, np.deg2rad(60.), .02, 30.)
    cam.set_perspective_parameters(.02, 30., float(K[0, 0]), float(K[1, 1]),
                                   float(K[0, 2]), float(K[1, 2]), float(K[0, 1]))
    q = robot.get_qpos()
    current = [0]
    stats = []
    samples = []
    with imageio.get_writer(a.out / "source_camera_replay.mp4", fps=float(trace["playback_fps"]),
                            macro_block_size=2, quality=8) as output:
        for i in selected:
            f = int(frames[i])
            source = cv2.resize(frame_rgb(cap, f, current), (width, height), interpolation=cv2.INTER_AREA)
            robot.set_root_pose(base_pose(*trace["base_se2"][i]))
            q[left] = rg.R1_LEFT_START
            q[arm] = [float(command[i][f"right_arm_joint_{j}_rad"]) for j in range(1, 7)]
            q[torso] = [float(command[i][f"torso_joint_{j}_rad"]) for j in range(1, 5)]
            q[fingers] = trace["grip"][i]
            robot.set_qpos(q)
            bottle.set_pose(pose(trace["T_world_object"][i]))
            camera_pose = trace["T_world_source_camera"][i].copy()
            camera_pose[:3, :3] = camera_pose[:3, :3] @ SAPIEN_TO_OPENCV
            cam.entity.set_pose(pose(camera_pose))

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

            for part, tint in (
                ("right_gripper_link", [113, 133, 230]),
                ("right_gripper_finger_link1", [255, 170, 66]),
                ("right_gripper_finger_link2", [75, 225, 210]),
                ("right_arm_link6", [130, 153, 210]),
            ):
                link_id = robot.find_link_by_name(part).entity.per_scene_id
                visible = seg == link_id
                panel[visible] = np.clip(.25*render[visible] + .75*np.asarray(tint), 0, 255).astype(np.uint8)
                contours, _ = cv2.findContours(visible.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(panel, contours, -1, tuple(tint), 1)
            panel[visible_object] = .08 * panel[visible_object] + .92 * render[visible_object]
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
                       visible_bottle_pixels=int(visible_object.sum()), rendered_gripper_pixels=int(visible_arm.sum()),
                       sam3_observed=bool(obs is not None), bottle_mask_iou=iou, bottle_center_error_px=px_error)
            stats.append(row)
            title(source, f"Source F{f}  |  {f/float(trace['video_fps']):.2f}s")
            text = f"Source camera | textured bottle + R1 hand | F{f}"
            if iou is not None:
                text += f" | bottle IoU {iou:.2f}"
            title(panel, text)
            output.append_data(np.hstack([source, panel]))
            if iou is not None and np.count_nonzero(visible_object) > 20:
                samples.append((iou, f, np.hstack([source, panel])))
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
                  gripper_visible_frames=sum(row["rendered_gripper_pixels"] > 0 for row in stats),
                  median_iou=float(np.median(ious)) if ious else None,
                  median_center_error_px=float(np.median(errors)) if errors else None,
                  p95_center_error_px=float(np.quantile(errors, .95)) if errors else None,
                  pixel_canvas=[width, height], source_frame_ids=[row["source_frame"] for row in stats],
                  camera_model="Stage 0 interpolated RAS world pose and RAS mean pinhole intrinsics",
                  object_geometry="textured SAM3D GLB; segmentation measured without virtual gripper occlusion",
                  rendered_robot="right gripper and distal link from frozen Stage 0 joint angles")
    (a.out / "source_reprojection.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k: v for k, v in report.items() if k != "source_frame_ids"}, indent=2))


if __name__ == "__main__":
    main()
