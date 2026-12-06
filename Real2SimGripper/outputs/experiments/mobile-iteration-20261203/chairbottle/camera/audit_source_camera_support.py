#!/usr/bin/env python3
"""Count bottle segmentation pixels for hold, nearest, and endpoint-bounded source-camera views.

This reads only the frozen chairbottle package and the frozen-A physics trace.
The interpolated pose uses linear translation plus quaternion SLERP; no pose
confidence is inferred. Exact rows are marked registered, other rows derived.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation, Slerp

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True,
                        help="Checkout root containing inputs/frozen and outputs/experiments")
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    package_root = root / "inputs/frozen/chairbottle"
    package = package_root / "package"
    evidence = root / "outputs/experiments/chairbottle-episode-20261202/chairbottle/evidence"
    sys.path[:0] = [str(root / "pipeline/shared"), str(root / "pipeline/agent3/stage2")]
    from cb_large_range_sim import _build_scene
    from replay_multicontact import add_object, add_supports, asset, resolved_supports

    meta = json.loads((package / "geometry.json").read_text())
    with np.load(evidence / "multicontact_trace.npz") as trace:
        trace_frames = trace["source_frames"].astype(int)
        qpos = trace["q_actual"]
        objects = trace["actual_object"]
    with np.load(package_root / "registered_cameras_37frames.npz") as camera_track:
        reg_frames = camera_track["source_frames"].astype(int)
        all_poses = camera_track["T_world_camera"]
        valid = camera_track["valid"].astype(bool)
        fx, fy, cx, cy = [float(camera_track[k]) for k in ("fx", "fy", "cx", "cy")]
        width, height = int(camera_track["width"]), int(camera_track["height"])
    valid_rows = np.flatnonzero(valid)
    if len(valid_rows) == 0:
        raise ValueError("No valid registered camera samples")
    rf = reg_frames[valid_rows]
    rp = all_poses[valid_rows]
    order = np.argsort(rf)
    rf, rp = rf[order], rp[order]
    row_for_frame = {int(frame): i for i, frame in enumerate(trace_frames)}
    first, last = int(rf[0]), int(rf[-1])
    requested_frames = list(range(first, last + 1))
    if any(frame not in row_for_frame for frame in requested_frames):
        raise ValueError("The physics trace does not cover the registered camera frame span")

    scene, robot = _build_scene(planar_base=True)
    material = scene.create_physical_material(1., .9, 0.)
    supports = resolved_supports(package, meta["supports"])
    if "scene_visual" in meta:
        supports = {name: {k: v for k, v in support.items() if k != "visual_mesh"}
                    for name, support in supports.items()}
        builder = scene.create_actor_builder()
        builder.add_visual_from_file(str(asset(package, meta["scene_visual"])))
        builder.build_static(name="source_scene_visual")
    add_supports(scene, supports, material, float(meta.get("support_height_m", .045)))
    with np.load(package / "paired_targets.npz") as pair:
        object_id = str(pair["object_ids"][0])
    obj = add_object(scene, package, object_id, meta["objects"][object_id], objects[0], material)
    camera = scene.add_camera("source_diag", width, height,
                              2*np.arctan(width/(2*fx)), .01, 30.)
    camera.set_perspective_parameters(.01, 30., fx, fy, cx, cy, 0.)

    def sapien_pose(opencv_c2w):
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((opencv_c2w[:3, 2],
                                        -opencv_c2w[:3, 0],
                                        -opencv_c2w[:3, 1]))
        pose[:3, 3] = opencv_c2w[:3, 3]
        return sapien.Pose(pose)

    def held_pose(frame):
        j = max(0, min(len(rf) - 1, int(np.searchsorted(rf, frame, side="right") - 1)))
        return rp[j], int(rf[j])

    def nearest_pose(frame):
        j = int(np.argmin(np.abs(rf - frame)))
        return rp[j], int(rf[j])

    def interpolated_pose(frame):
        exact = np.flatnonzero(rf == frame)
        if len(exact):
            return rp[int(exact[0])], frame, frame
        right = int(np.searchsorted(rf, frame))
        left = right - 1
        if left < 0 or right >= len(rf):
            raise ValueError(f"Frame {frame} lacks both interpolation endpoints")
        u = (frame - rf[left]) / (rf[right] - rf[left])
        pose = np.eye(4)
        pose[:3, 3] = (1-u) * rp[left, :3, 3] + u * rp[right, :3, 3]
        rotations = Rotation.from_matrix(rp[[left, right], :3, :3])
        pose[:3, :3] = Slerp([float(rf[left]), float(rf[right])], rotations)(
            [float(frame)]).as_matrix()[0]
        return pose, int(rf[left]), int(rf[right])

    def visible_bottle_pixels(frame, trace_row, camera_pose):
        robot.set_root_pose(sapien.Pose())
        robot.set_qpos(qpos[trace_row])
        obj.set_pose(sapien.Pose(
            p=objects[trace_row, :3, 3],
            q=Rotation.from_matrix(objects[trace_row, :3, :3]).as_quat()[[3, 0, 1, 2]]))
        camera.entity.set_pose(sapien_pose(camera_pose))
        scene.update_render()
        camera.take_picture()
        segmentation = camera.get_picture("Segmentation")[:, :, 1]
        return int(np.count_nonzero(segmentation == obj.per_scene_id))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    totals = {"hold": [], "nearest": [], "interp": []}
    with args.output_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_frame", "execution_row", "pose_label",
                         "held_from_frame", "nearest_frame", "interp_left_frame",
                         "interp_right_frame", "pixels_hold_last", "pixels_nearest",
                         "pixels_interp"])
        for frame in requested_frames:
            trace_row = row_for_frame[frame]
            held, held_frame = held_pose(frame)
            nearest, nearest_frame = nearest_pose(frame)
            interp, left, right = interpolated_pose(frame)
            pixels = (
                visible_bottle_pixels(frame, trace_row, held),
                visible_bottle_pixels(frame, trace_row, nearest),
                visible_bottle_pixels(frame, trace_row, interp),
            )
            label = "registered" if frame in rf else "derived"
            writer.writerow([frame, trace_row, label, held_frame, nearest_frame,
                             left, right, *pixels])
            for key, count in zip(totals, pixels):
                totals[key].append(count)
    for key, values in totals.items():
        values = np.asarray(values)
        print(f"{key}: bottle_mask_visible={int((values > 0).sum())}/{len(values)} "
              f"median_pixels={int(np.median(values))} max_pixels={int(values.max())}")
    print(f"wrote {args.output_csv}")

if __name__ == "__main__":
    main()
