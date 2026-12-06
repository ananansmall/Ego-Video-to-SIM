"""Measure head-camera object visibility from a frozen physical replay, without stepping dynamics."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "pipeline/shared"), str(ROOT / "pipeline/agent3/stage2")]
from r1_head_view import HEAD_FOV_Y, HEAD_WIDTH, HEAD_HEIGHT
from cb_large_range_sim import _build_scene
from replay_multicontact import add_object, add_supports, asset, resolved_supports
from render_multicontact import underlay_coplanar_ground_visual


def build_head_scene(package, meta, object_id, object_pose, *, floor_underlay=True):
    scene, robot = _build_scene(planar_base=True)
    material = scene.create_physical_material(1., .9, 0.)
    supports = resolved_supports(package, meta["supports"])
    if "scene_visual" in meta:
        supports = {name: {k: v for k, v in s.items() if k != "visual_mesh"} for name, s in supports.items()}
        builder = scene.create_actor_builder()
        scene_visual = asset(package, meta["scene_visual"])
        builder.add_visual_from_file(str(scene_visual))
        builder.build_static(name="source_scene_visual")
        if floor_underlay:
            underlay_coplanar_ground_visual(scene, scene_visual)
    add_supports(scene, supports, material, float(meta.get("support_height_m", .045)))
    obj = add_object(scene, package, object_id, meta["objects"][object_id], object_pose, material)
    head = scene.add_mounted_camera("head", robot.find_link_by_name("zed_link").entity,
        sapien.Pose([0, 0, 0], [.5, .5, -.5, .5]), HEAD_WIDTH, HEAD_HEIGHT, HEAD_FOV_Y, .001, 30.)
    head.set_fovx(np.deg2rad(100.83704311108994))
    head.set_fovy(HEAD_FOV_Y)
    return scene, robot, obj, head


def audit(package, physics, destination):
    meta = json.loads((package / "geometry.json").read_text())
    trace_path = physics / "multicontact_trace.npz"
    trace_sha = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    with np.load(trace_path) as trace, np.load(physics / "camera_poses.npz") as cam:
        if str(trace["loaded_pair_sha256"]) != hashlib.sha256((package / "paired_targets.npz").read_bytes()).hexdigest():
            raise ValueError("Pair does not match the physics trace")
        np.testing.assert_array_equal(trace["source_frames"], cam["source_frames"])
        frames, q, poses = trace["source_frames"], trace["q_actual"], trace["actual_object"]
        head_poses = cam["T_world_head_sapien"]
        source_valid = cam["source_valid"]
        source_poses = cam["T_world_source_opencv"]
    with np.load(package / "paired_targets.npz") as pair:
        object_id = str(pair["object_ids"][0])
    scene, robot, obj, head = build_head_scene(package, meta, object_id, poses[0])
    K = head.get_intrinsic_matrix()
    names = {entity.per_scene_id: entity.name for entity in scene.entities}
    with destination.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["row", "execution_frame", "center_u", "center_v", "center_forward_m",
                         "saved_pose_convention", "source_axis_delta_deg", "bottle_axis_delta_deg", "center_in_view", "visible_object_pixels", "center_pixel_entity", "center_pixel_depth_m", "object_id", "trace_sha256"])
        for i, frame in enumerate(frames):
            robot.set_root_pose(sapien.Pose())
            robot.set_qpos(q[i])
            obj.set_pose(sapien.Pose(poses[i]))
            scene.update_render()
            pose = head.get_global_pose().to_transformation_matrix()
            if np.allclose(pose, head_poses[i], atol=1e-4):
                convention = "optical_mount"
            elif np.allclose(head.get_entity_pose().to_transformation_matrix(), head_poses[i], atol=1e-4):
                convention = "parent_link"
            else:
                raise ValueError(f"Saved pose does not match the measured robot at row {i}")
            head.take_picture()
            seg = head.get_picture("Segmentation")[:, :, 1]
            depth = -head.get_picture("Position")[:, :, 2]
            fwd, left, up = pose[:3, :3].T @ (poses[i, :3, 3] - pose[:3, 3])
            u, v = (K @ [-left, -up, fwd])[:2] / fwd if fwd else (np.nan, np.nan)
            inside = bool(fwd > 0 and 0 <= u < 480 and 0 <= v < 270)
            center = (int(v), int(u)) if inside else None
            source_angle = np.nan
            if source_valid[i]:
                dot = np.dot(pose[:3, 0], source_poses[i, :3, 2])
                source_angle = np.degrees(np.arccos(np.clip(dot, -1, 1)))
            bottle_angle = np.degrees(np.arctan2(np.hypot(left, up), fwd))
            writer.writerow([i, int(frame), u, v, fwd, convention, source_angle, bottle_angle, int(inside), int((seg == obj.per_scene_id).sum()),
                             names.get(int(seg[center]), "background") if inside else "",
                             float(depth[center]) if inside else "", object_id, trace_sha])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "physics", "output_csv"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    audit(args.package, args.physics, args.output_csv)
