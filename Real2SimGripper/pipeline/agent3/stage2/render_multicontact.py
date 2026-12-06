#!/usr/bin/env python3
"""Render a PhysX trace with four views and the R1 head and right wrist cameras."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "pipeline/shared"), str(ROOT / "pipeline/agent3/stage0"), str(ROOT / "pipeline/agent3/stage2")]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r1_head_view import HEAD_FOV_Y, HEAD_WIDTH, HEAD_HEIGHT
from cb_large_range_sim import rg
from replay_multicontact import add_object, add_supports, asset, resolved_supports


def underlay_coplanar_ground_visual(scene, scene_visual):
    """Use the registered floor where it exists and keep a visual backdrop beyond it."""
    if Path(scene_visual).suffix.lower() not in (".glb", ".gltf"):
        return False
    import trimesh

    model = trimesh.load(scene_visual, force="scene")
    for node in model.graph.nodes_geometry:
        if node.lower().split("_", 1)[0] != "floor":
            continue
        transform, mesh = model.graph[node]
        vertices = model.geometry[mesh].vertices
        z = vertices @ transform[2, :3] + transform[2, 3]
        if np.max(np.abs(z)) > .0001:
            continue
        ground, = [actor for actor in scene.get_all_actors() if actor.name == "ground"]
        drawing, = [part for part in ground.components if hasattr(part, "render_shapes")]
        plane, = drawing.render_shapes
        pose = plane.get_local_pose()
        # SAPIEN locks shape poses after attachment. Use a separate visual-only
        # actor 1 mm lower; the actual PhysX plane stays at its original height.
        builder = scene.create_actor_builder()
        builder.add_plane_visual(sapien.Pose(p=[0., 0., -.001], q=pose.q), [10, 10, 10])
        builder.build_static(name="ground_visual_underlay")
        drawing.visibility = 0.
        return True
    return False


def draw_pad_path(picture, camera, positions, color):
    import cv2
    from stage0_render import project

    pixels, inside = project(camera, positions)
    visible = np.flatnonzero(inside)
    for span in np.split(visible, np.flatnonzero(np.diff(visible) != 1) + 1):
        if len(span) >= 2:
            line = np.rint(pixels[span]).astype(np.int32)
            cv2.polylines(picture, [line], False, (245, 245, 245), 4, cv2.LINE_AA)
            cv2.polylines(picture, [line], False, color, 2, cv2.LINE_AA)
    if inside[-1]:
        head = tuple(np.rint(pixels[-1]).astype(int))
        cv2.circle(picture, head, 5, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.circle(picture, head, 3, color, -1, cv2.LINE_AA)


def read_source_cameras(path, frames, source, *, spatial=None, geometry=None):
    from stage0_spatial import load_source_cameras
    from stage0_trace import sha256

    if source is None:
        raise ValueError("Source camera tracks require the original source video")
    return load_source_cameras(path, frames, sha256(source), spatial=spatial, geometry=geometry)


def registered_camera_intrinsics(npz_path):
    """fx, fy, cx, cy, width, height of a registered source camera, or None.

    Reads the npz's own intrinsics keys when present, else the registration
    evidence JSON beside it (frames.intrinsics of the registration run).
    """
    import json

    with np.load(npz_path, allow_pickle=False) as cameras:
        if {"fx", "fy", "cx", "cy"} <= set(cameras.files):
            width = int(cameras["width"]) if "width" in cameras.files else 0
            height = int(cameras["height"]) if "height" in cameras.files else 0
            return (float(cameras["fx"]), float(cameras["fy"]), float(cameras["cx"]),
                    float(cameras["cy"]), width, height)
    evidence = Path(npz_path).parent / "registration_evidence.json"
    if evidence.is_file():
        data = json.loads(evidence.read_text()).get("frames", {}).get("intrinsics", {})
        if "fx" in data:
            wh = data.get("resolution_wh") or [0, 0]
            return (float(data["fx"]), float(data["fy"]), float(data["cx"]),
                    float(data["cy"]), int(wh[0]), int(wh[1]))
    return None


def write_camera_heading(path, frames, head_poses, source_poses, valid, shared_world=False, base=None):
    def angles(forward):
        horizontal = np.linalg.norm(forward[:, :2], axis=1)
        yaw = np.arctan2(forward[:, 1], forward[:, 0])
        pitch = np.arctan2(forward[:, 2], horizontal)
        return yaw, np.degrees(pitch), horizontal > 1e-4

    source_yaw, source_pitch, source_yaw_valid = angles(source_poses[valid, :3, 2])
    # SAPIEN cameras look along local +X. The source OpenCV pose uses local +Z.
    head_yaw, head_pitch, head_yaw_valid = angles(head_poses[valid, :3, 0])
    comparable_yaw = source_yaw_valid & head_yaw_valid
    relative = np.full((len(source_yaw), 2), np.nan)
    if comparable_yaw.any():
        pair = np.stack((source_yaw[comparable_yaw], head_yaw[comparable_yaw]), axis=1)
        pair = np.unwrap(pair, axis=0)
        relative[comparable_yaw] = np.degrees(pair - pair[0])
    values = np.full((len(frames), 7), np.nan)
    values[valid, :4] = np.column_stack((relative, source_pitch, head_pitch))
    if shared_world:
        rows = np.flatnonzero(valid)[comparable_yaw]
        values[rows, 4] = np.degrees(source_yaw[comparable_yaw])
        values[rows, 5] = np.degrees(np.arctan2(
            np.sin(head_yaw[comparable_yaw] - source_yaw[comparable_yaw]),
            np.cos(head_yaw[comparable_yaw] - source_yaw[comparable_yaw])))
    if base is not None:
        values[:, 6] = np.degrees(base[:, 2])
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_frame", "source_pose_valid", "source_yaw_from_anchor_deg",
                         "head_yaw_from_anchor_deg", "source_pitch_deg", "head_pitch_deg",
                         "source_world_yaw_deg", "head_minus_source_world_yaw_deg", "actual_base_world_yaw_deg"))
        writer.writerows((int(f), int(ok), *(x if np.isfinite(x) else "" for x in row))
                         for f, ok, row in zip(frames, valid, values))


from replay_timing import replay_source_rows


def render(package, output, source=None, stage0=None, registered_cameras=None, source_cameras=None):
    pair_bytes = (package/"paired_targets.npz").read_bytes()
    pair_hash = hashlib.sha256(pair_bytes).hexdigest()
    with np.load(io.BytesIO(pair_bytes), allow_pickle=False) as targets:
        pair_frames = targets["src_frames"]
        ids = np.asarray(targets["object_ids"]).astype(str)
        source_fps = float(targets["video_fps"])
        spatial = {key: targets[key] for key in ("spatial_geometry_sha256", "spatial_scale_factor")
                   if key in targets}
    geometry = (package/"geometry.json").read_bytes()
    if "spatial_geometry_sha256" in spatial:
        if hashlib.sha256(geometry).hexdigest() != str(spatial["spatial_geometry_sha256"].item()):
            raise ValueError("Render geometry differs from the frozen Stage 0 scale")
    meta = json.loads(geometry)
    trace_path = output/"multicontact_trace.npz"
    with np.load(trace_path, allow_pickle=False) as trace:
        frames = trace["source_frames"].copy()
        reference_rows = replay_source_rows(trace, pair_frames)
        if "loaded_pair_sha256" in trace and str(trace["loaded_pair_sha256"].item()) != pair_hash:
            raise ValueError("Physics trace belongs to a different pair")
        base = trace.get("base_world_se2")
        qpos = trace["q_actual"].copy()
        objects = trace["actual_object"].copy()
        if stage0 is not None:
            measured_pad = trace["actual_pad"][:, :3, 3]
            verdict_path = output/"verdict.json"
            verdict = json.loads(verdict_path.read_text()) if verdict_path.is_file() else {}
            block_frame = int(verdict.get("carry_block_source_frame", -1))
            blocked = np.zeros(len(frames), dtype=bool)
            if "carry_blocked_rows" in trace:
                blocked = np.asarray(trace["carry_blocked_rows"], dtype=bool)
            elif block_frame >= 0 and "transport_lock_rows" in trace:
                blocked = (frames >= block_frame) & trace["transport_lock_rows"]
        playback_fps = float(trace["playback_fps"] if "playback_fps" in trace else source_fps)
    if len(qpos) != len(frames) or len(objects) != len(frames):
        raise ValueError("Physics poses must cover the entire source-frame axis")
    if stage0 is not None:
        import cv2

        identity = stage0.read_bytes()
        manifest_path = package/"agile_pair_manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        if manifest and hashlib.sha256(identity).hexdigest() != manifest.get("stage0_sha256"):
            raise ValueError("Overlay Stage 0 differs from the pair's frozen Stage 0")
        if not manifest:
            print("NOTE: package has no pair manifest; Stage 0 overlay binds by the shared "
                  "source-frame axis (the caller sha-locks the Stage 0 input)")
        with np.load(io.BytesIO(identity), allow_pickle=False) as reference:
            if not np.array_equal(reference["src_frames"], pair_frames):
                raise ValueError("Overlay Stage 0 and physics trace have different source frames")
            reference_pad = reference["T_world_pad"][reference_rows, :3, 3]
        if reference_pad.shape != (len(frames), 3) or measured_pad.shape != reference_pad.shape:
            raise ValueError("Overlay needs a Stage 0 and measured pad position for each trace row")
        if blocked.shape != (len(frames),):
            raise ValueError("Carry-blocked mask must align with the physics trace")
    supports = resolved_supports(package, meta["supports"])
    object_id = ids[0]
    scene, robot = __import__("cb_large_range_sim")._build_scene(planar_base=True)
    material = scene.create_physical_material(1., .9, 0.)
    if "scene_visual" in meta:
        supports_for_render = {name: {k:v for k,v in item.items() if k != "visual_mesh"}
                               for name,item in supports.items()}
    else:
        supports_for_render = supports
    add_supports(scene, supports_for_render, material, float(meta.get("support_height_m", .045)))
    if "scene_visual" in meta:
        builder = scene.create_actor_builder()
        scene_visual = asset(package, meta["scene_visual"])
        builder.add_visual_from_file(str(scene_visual))
        builder.build_static(name="source_scene_visual")
        underlay_coplanar_ground_visual(scene, scene_visual)
    body = add_object(scene, package, object_id, meta["objects"][object_id],
                      objects[0], material)
    front, side, overhead = [
        scene.add_camera(name, 480, 360, np.deg2rad(fov), .025, 30.)
        for name, fov in (("front", 51), ("side", 51), ("overhead", 54))]
    # GalaxeaManipSim galaxea_sim/robots/r1.py::_add_sensors, scaled to video resolution.
    optical_mount = sapien.Pose([0, 0, 0], [.5, .5, -.5, .5])
    head = scene.add_mounted_camera("head", robot.find_link_by_name("zed_link").entity,
                                    optical_mount, HEAD_WIDTH, HEAD_HEIGHT, HEAD_FOV_Y, .001, 30.)
    wrist_pitch = sapien.Pose()
    wrist_pitch.set_rpy([np.deg2rad(-10), 0, 0])
    wrist_link = robot.find_link_by_name("right_realsense_link")
    wrist_mount = wrist_pitch * optical_mount
    hand = scene.add_mounted_camera("right_wrist", wrist_link.entity, wrist_mount,
                                    480, 360, np.deg2rad(44.5846756133851), .001, 30.)
    head.set_fovx(np.deg2rad(100.83704311108994))
    head.set_fovy(HEAD_FOV_Y)
    hand.set_fovx(np.deg2rad(55.702802294064554))
    hand.set_fovy(np.deg2rad(44.5846756133851))
    centers = np.array([d["center"] for d in supports.values()], dtype=float)
    middle = centers.mean(axis=0)
    middle[2] += float(meta.get("render_target_height_m", .5))
    framing = max(1., float(np.linalg.norm(centers[:,:2]-middle[:2], axis=1).max()/.7))
    front.entity.set_pose(rg.look_at_pose(middle+framing*np.array([-1.55, -1.35, .95]), middle))
    side.entity.set_pose(rg.look_at_pose(middle+framing*np.array([1.68, -.39, .85]), middle))
    overhead.entity.set_pose(rg.look_at_pose(middle+framing*np.array([.03, -.10, 2.10]), middle))
    head_poses = np.empty((len(frames), 4, 4))
    wrist_poses = np.empty_like(head_poses)
    source_poses = np.full_like(head_poses, np.nan)
    source_valid = np.zeros(len(frames), bool)
    source_in_world = registered_cameras is not None
    if source_cameras is not None:
        source_poses, source_valid, source_in_world = read_source_cameras(
            source_cameras, frames, source, spatial=spatial, geometry=meta)
    elif registered_cameras is not None:
        source_poses, source_valid, source_in_world = read_source_cameras(
            registered_cameras, frames, source, spatial=spatial, geometry=meta)
        if not source_in_world:
            raise ValueError("Registered rendering requires T_world_camera in the simulation world")
    # round3: render the same simulation state from the registered source cameras
    # themselves (OpenCV c2w in this world). Only rows carrying a valid registered
    # pose are true source views; the timeline video holds the last registered view
    # with an explicit slate, and the sync video covers exactly the registered rows.
    source_sim_on = False
    source_view = None
    src_w = src_h = 0
    first_valid = -1
    if registered_cameras is not None and source_in_world and source_valid.any():
        intr = registered_camera_intrinsics(registered_cameras)
        if intr is None:
            print("WARNING: registered cameras carry no intrinsics; source-camera sim skipped")
        else:
            fx, fy, cx, cy, src_w, src_h = intr
            src_w = src_w or 480
            src_h = src_h or 640
            source_view = scene.add_camera("source_registered", src_w, src_h,
                                           2*np.arctan(src_w/2/fx), .01, 30.)
            source_view.set_perspective_parameters(.01, 30., fx, fy, cx, cy, 0.)
            source_sim_on = True
            from stage0_render import check_projection
            first_valid = int(np.flatnonzero(source_valid)[0])
            pose = source_poses[first_valid]
            mount = np.eye(4)
            mount[:3, :3] = np.column_stack((pose[:3, 2], -pose[:3, 0], -pose[:3, 1]))
            mount[:3, 3] = pose[:3, 3]
            source_view.entity.set_pose(sapien.Pose(mount))
            check_projection(source_view, pose[:3, 3], pose[:3, 3] + pose[:3, 2])
    output.mkdir(parents=True, exist_ok=True)
    if source_sim_on:
        import cv2
        first_valid_frame = int(frames[first_valid])
        last_source_row = -1
    with imageio.get_writer(output/"four_views.mp4", fps=playback_fps, macro_block_size=8) as tiled, \
         imageio.get_writer(output/"robot_head.mp4", fps=playback_fps, macro_block_size=2) as head_video, \
         imageio.get_writer(output/"robot_wrist.mp4", fps=playback_fps, macro_block_size=8) as wrist, \
         contextlib.ExitStack() as stack:
        source_video = (stack.enter_context(imageio.get_writer(
            output/"source_camera_sim.mp4", fps=playback_fps, macro_block_size=8))
            if source_sim_on else None)
        if source_sim_on:
            original_video = stack.enter_context(imageio.get_reader(source))
            sync = stack.enter_context(imageio.get_writer(output/"source_camera_sync.mp4", fps=6, macro_block_size=2))
            follow = stack.enter_context(imageio.get_writer(output/"camera_follow.mp4", fps=6, macro_block_size=2))
        for i, (q, obj) in enumerate(zip(qpos, objects)):
            robot.set_root_pose(sapien.Pose())
            robot.set_qpos(q)
            body.set_pose(sapien.Pose(p=obj[:3, 3],
                q=Rotation.from_matrix(obj[:3, :3]).as_quat()[[3, 0, 1, 2]]))
            if source_sim_on and source_valid[i]:
                pose = source_poses[i]
                # OpenCV c2w (x right, y down, z forward) -> SAPIEN camera
                # (+x forward, +y left, +z up).
                mount = np.eye(4)
                mount[:3, :3] = np.column_stack((pose[:3, 2], -pose[:3, 0], -pose[:3, 1]))
                mount[:3, 3] = pose[:3, 3]
                source_view.entity.set_pose(sapien.Pose(mount))
                last_source_row = i
            scene.update_render()
            head_poses[i] = head.get_global_pose().to_transformation_matrix()
            wrist_poses[i] = hand.get_global_pose().to_transformation_matrix()
            if i == 0:
                from stage0_render import check_projection
                for sensor, world_pose in ((head, head_poses[i]), (hand, wrist_poses[i])):
                    eye = world_pose[:3, 3]
                    check_projection(sensor, eye, eye + world_pose[:3, 0])
            pictures = []
            for view in (front, side, head, overhead, hand):
                view.take_picture()
                picture = np.uint8(255*np.clip(view.get_picture("Color")[:, :, :3], 0, 1))
                if stage0 is not None:
                    draw_pad_path(picture, view, reference_pad[:i+1], (12, 12, 12))
                    draw_pad_path(picture, view, measured_pad[:i+1], (235, 50, 45))
                    cv2.rectangle(picture, (4, 4), (291, 25), (245, 245, 245), -1)
                    cv2.putText(picture, "Black: Stage 0   Red: measured pad", (9, 19),
                                cv2.FONT_HERSHEY_SIMPLEX, .46, (30, 30, 30), 1, cv2.LINE_AA)
                    if blocked[i]:
                        label = (f"Carry path blocked at F{block_frame}" if block_frame >= 0
                                 else "Carry path blocked")
                        cv2.rectangle(picture, (4, 28), (291, 51), (245, 245, 245), -1)
                        cv2.putText(picture, label, (9, 44), cv2.FONT_HERSHEY_SIMPLEX,
                                    .48, (155, 20, 20), 1, cv2.LINE_AA)
                pictures.append(picture)
            head_panel = np.pad(pictures[2], ((45, 45), (0, 0), (0, 0)))
            tiled.append_data(np.vstack((np.hstack(pictures[:2]), np.hstack((head_panel, pictures[3])))))
            head_video.append_data(pictures[2])
            wrist.append_data(pictures[4])
            if source_sim_on:
                if last_source_row >= 0:
                    source_view.take_picture()
                    sim_view = np.uint8(255*np.clip(
                        source_view.get_picture("Color")[:, :, :3], 0, 1))
                    if stage0 is not None:
                        draw_pad_path(sim_view, source_view, reference_pad[:i+1], (12, 12, 12))
                        draw_pad_path(sim_view, source_view, measured_pad[:i+1], (235, 50, 45))
                    cv2.rectangle(sim_view, (4, 4), (src_w-17, 25), (245, 245, 245), -1)
                    cv2.putText(sim_view, "Black: Stage 0 pad (registered)  Red: measured pad",
                                (9, 19), cv2.FONT_HERSHEY_SIMPLEX, .42, (30, 30, 30), 1, cv2.LINE_AA)
                    if not source_valid[i]:
                        label = (f"Held from F{int(frames[last_source_row])}: no registered camera at F{int(frames[i])}")
                        cv2.rectangle(sim_view, (4, 28), (src_w-17, 51), (245, 245, 245), -1)
                        cv2.putText(sim_view, label, (9, 44), cv2.FONT_HERSHEY_SIMPLEX,
                                    .40, (155, 20, 20), 1, cv2.LINE_AA)
                else:
                    sim_view = np.full((src_h, src_w, 3), 70, np.uint8)
                    cv2.putText(sim_view, f"No registered camera before F{first_valid_frame}",
                                (12, src_h//2), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 230, 230),
                                1, cv2.LINE_AA)
                source_video.append_data(sim_view)
                if source_valid[i]:
                    frame = int(frames[i])
                    original = original_video.get_data(frame)
                    panels = []
                    for img in (original, sim_view, pictures[2]):
                        width = max(2, 2 * round(360 * img.shape[1] / img.shape[0] / 2))
                        panels.append(cv2.resize(img, (width, 360)))
                    for writer, count in ((sync, 2), (follow, 3)):
                        strip = np.hstack(panels[:count])
                        bar = np.full((30, strip.shape[1], 3), 245, np.uint8)
                        x = 0
                        for title, panel in zip((f"F{frame}  Source", "Registered sim", "Mounted R1 head"), panels[:count]):
                            cv2.putText(bar, title, (x + 4, 20), cv2.FONT_HERSHEY_SIMPLEX,
                                        .46, (25, 25, 25), 1, cv2.LINE_AA)
                            x += panel.shape[1]
                        writer.append_data(np.vstack((bar, strip)))
    # Existing callers still refer to this historical wrist filename.
    shutil.copyfile(output/"robot_wrist.mp4", output/"robot_fpv.mp4")
    np.savez_compressed(output/"camera_poses.npz", source_frames=frames,
                        T_world_head_sapien=head_poses, T_world_wrist_sapien=wrist_poses,
                        K_head=head.get_intrinsic_matrix(), head_size_wh=[head.get_width(), head.get_height()],
                        K_source=source_view.get_intrinsic_matrix() if source_sim_on else np.empty((0, 0)),
                        source_size_wh=[src_w, src_h],
                        T_world_source_opencv=source_poses if source_in_world else np.full_like(source_poses, np.nan),
                        T_ras_source_opencv=source_poses if not source_in_world else np.full_like(source_poses, np.nan),
                        source_valid=source_valid)
    if source_valid.any():
        write_camera_heading(output/"camera_heading.csv", frames, head_poses, source_poses, source_valid,
                             source_in_world, base)
    if source_sim_on:
        with (output/"source_camera_sim_frames.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sim_video_frame", "source_frame", "registered_view", "held_from_source_frame"))
            held = None
            for n, frame in enumerate(frames):
                if source_valid[n]:
                    held = int(frame)
                writer.writerow((n, int(frame), int(source_valid[n]), held if held is not None else ""))
        print(f"source-camera sim: {int(source_valid.sum())} registered views on the full "
              f"{len(frames)}-row timeline; sync video covers the registered rows only")
    if source is not None:
        from render_source_and_sim import compose
        compose(source, output/"four_views.mp4", output/"source_and_sim.mp4",
                ("Front", "Side", "R1 Head ZED", "Overhead"),
                source_fps, int(pair_frames[0]), int(pair_frames[-1])+1,
                trace=trace_path, playback_fps=playback_fps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--stage0", type=Path, help="Draw frozen Stage 0 in black and measured pad in red")
    cameras = parser.add_mutually_exclusive_group()
    cameras.add_argument("--source-cameras", type=Path,
                         help="Same-video camera track from RAS/VGGT or metric registration")
    cameras.add_argument("--registered-cameras", type=Path,
                        help="Optional source camera poses in this physics world's metric frame")
    args = parser.parse_args()
    render(args.package.resolve(), args.output.resolve(), args.source, args.stage0,
           args.registered_cameras, args.source_cameras)


if __name__ == "__main__":
    main()

