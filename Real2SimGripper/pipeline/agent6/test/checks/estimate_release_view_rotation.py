#!/usr/bin/env python3
"""Measure release-view angles from the recorded camera and object poses."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from r1_camera_yaw import find_default_urdf

SAPIEN_TO_OPTICAL = np.eye(4)
SAPIEN_TO_OPTICAL[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-15:
        raise ValueError("Cannot normalize a zero direction")
    return vector / norm


def angle(a, b):
    return math.acos(float(np.clip(np.dot(a, b), -1., 1.)))


def pixel_for_ray(ray, intrinsic):
    if ray[2] <= 0.:
        return None
    uvw = intrinsic @ ray
    return (uvw[:2] / uvw[2]).tolist()


def ray_for_pixel(u, v, intrinsic):
    return unit(np.linalg.solve(intrinsic, np.array([u, v, 1.])))


def on_minor_arc(point, start, end):
    return angle(start, point) + angle(point, end) <= angle(start, end) + 1e-8


def nearest_fov_ray(direction, intrinsic, width, height):
    direction = unit(direction)
    uv = pixel_for_ray(direction, intrinsic)
    inside = (uv is not None and 0. <= uv[0] < width
              and 0. <= uv[1] < height)
    if inside:
        return 0., None, uv

    corners = [
        ray_for_pixel(0., 0., intrinsic),
        ray_for_pixel(width, 0., intrinsic),
        ray_for_pixel(width, height, intrinsic),
        ray_for_pixel(0., height, intrinsic),
    ]
    candidates = []
    for start, end in zip(corners, corners[1:] + corners[:1]):
        candidates.extend((start, end))
        normal = np.cross(start, end)
        normal = unit(normal)
        projection = direction - np.dot(direction, normal) * normal
        if np.linalg.norm(projection) > 1e-12:
            projection = unit(projection)
            for point in (projection, -projection):
                if on_minor_arc(point, start, end):
                    candidates.append(point)
    nearest = max(candidates, key=lambda point: float(np.dot(direction, point)))
    return math.degrees(angle(direction, nearest)), nearest, pixel_for_ray(nearest, intrinsic)


def inspect_head_chain(urdf):
    root = ET.parse(urdf).getroot()
    joints_by_child = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
    chain = []
    link = "zed_link"
    while link != "base_link":
        joint = joints_by_child[link]
        chain.append(joint)
        link = joint.find("parent").get("link")
    joints = []
    for joint in reversed(chain):
        kind = joint.get("type")
        axis = joint.find("axis")
        limit = joint.find("limit")
        joints.append({
            "name": joint.get("name"),
            "type": kind,
            "active": kind in ("revolute", "continuous", "prismatic"),
            "axis_xyz": None if axis is None else [float(x) for x in axis.get("xyz", "0 0 0").split()],
            "limits_rad_or_m": (None if limit is None else {
                key: (float(limit.get(key)) if limit.get(key) is not None else None)
                for key in ("lower", "upper")
            }),
        })
    active = [joint["name"] for joint in joints if joint["active"]]
    return {
        "base_link": "base_link",
        "camera_link": "zed_link",
        "joint_chain_base_to_camera": joints,
        "active_joint_names": active,
        "active_joint_count": len(active),
    }


def analyze(run, output, urdf):
    episode = run / "episode/episode.hdf5"
    trace_path = run / "physics/multicontact_trace.npz"
    with np.load(trace_path, allow_pickle=False) as z:
        trace = {key: z[key] for key in ("source_frames", "source_time_frames", "authorized_release")}
    with h5py.File(episode) as h:
        execution_frames = h["timeline/execution_frame"][:]
        source_video_frames = h["timeline/source_video_frame"][:]
        source_times = h["timeline/source_time_frames"][:]
        camera_sapien = h["vision/T_world_head_sapien"][:]
        intrinsic = h["vision/K_head"][:].astype(float)
        width, height = map(int, h["vision/head_size_wh"][:])
        objects_world = h["object/T_world_object"][:, :3, 3]
    frames = np.asarray(trace["source_frames"], dtype=np.int64)
    times = np.asarray(trace["source_time_frames"], dtype=float)
    authorized = np.asarray(trace["authorized_release"], dtype=bool)
    if not (len(frames) == len(execution_frames) == len(camera_sapien) == len(objects_world)):
        raise ValueError("Trace and episode row counts differ")
    np.testing.assert_array_equal(frames, execution_frames)
    np.testing.assert_allclose(times, source_times, atol=1e-8, rtol=0.)
    if intrinsic.shape != (3, 3) or width <= 0 or height <= 0:
        raise ValueError("Invalid head-camera intrinsics or image dimensions")
    release_indices = np.flatnonzero(authorized)
    if not len(release_indices):
        raise ValueError("Trace contains no authorized-release rows")

    rows = []
    for index in release_indices:
        camera_optical = camera_sapien[index] @ SAPIEN_TO_OPTICAL
        object_world = objects_world[index]
        object_camera = camera_optical[:3, :3].T @ (object_world - camera_optical[:3, 3])
        direction = unit(object_camera)
        uv = pixel_for_ray(object_camera, intrinsic)
        min_rotation, nearest_ray, nearest_uv = nearest_fov_ray(
            direction, intrinsic, width, height)
        rows.append({
            "replay_row": int(index),
            "execution_frame": int(execution_frames[index]),
            "source_frame": int(frames[index]),
            "source_video_frame": int(source_video_frames[index]),
            "source_time_frame": float(times[index]),
            "object_center_world_m": object_world.tolist(),
            "object_center_camera_optical_xyz_m": object_camera.tolist(),
            "camera_world_optical_pose": camera_optical.tolist(),
            "center_pixel_uv": uv,
            "center_in_image": bool(uv is not None and 0. <= uv[0] < width
                                    and 0. <= uv[1] < height),
            "pointing_angle_to_center_deg": math.degrees(math.acos(float(np.clip(direction[2], -1., 1.)))),
            "pointing_yaw_right_deg": math.degrees(math.atan2(direction[0], direction[2])),
            "pointing_pitch_down_deg": math.degrees(math.atan2(
                direction[1], math.hypot(direction[0], direction[2]))),
            "minimum_camera_rotation_to_include_center_deg": min_rotation,
            "nearest_boundary_pixel_uv": nearest_uv,
            "nearest_boundary_ray_camera_optical": None if nearest_ray is None else nearest_ray.tolist(),
        })
    rotations = [row["minimum_camera_rotation_to_include_center_deg"] for row in rows]
    pointing = [row["pointing_angle_to_center_deg"] for row in rows]
    result = {
        "case": run.parent.name,
        "run_role": "A_baseline",
        "episode": episode.relative_to(run).as_posix(),
        "episode_sha256": digest(episode),
        "trace": trace_path.relative_to(run).as_posix(),
        "trace_sha256": digest(trace_path),
        "coordinate_convention": {
            "world": "SAPIEN world coordinates in meters",
            "camera_optical": "OpenCV optical frame: +X right, +Y down, +Z forward",
            "camera_conversion": "T_world_head_sapien multiplied by [[0,0,1],[-1,0,0],[0,-1,0]]",
            "intrinsics": "recorded per-episode K_head",
            "image_bounds_px": [0, width, 0, height],
            "pointing_angle": "3D angle from optical +Z to object-center ray",
            "minimum_rotation": "shortest 3D camera rotation with camera center fixed that moves the object-center ray into the recorded image frustum",
        },
        "camera_intrinsic_matrix": intrinsic.tolist(),
        "image_size_wh": [width, height],
        "release_window": {
            "rows": len(rows),
            "first_source_frame": rows[0]["source_frame"],
            "last_source_frame": rows[-1]["source_frame"],
            "center_in_image_rows": sum(row["center_in_image"] for row in rows),
        },
        "summary_deg": {
            "minimum_rotation_to_include_center_min": min(rotations),
            "minimum_rotation_to_include_center_median": float(np.median(rotations)),
            "minimum_rotation_to_include_center_max": max(rotations),
            "pointing_angle_to_center_min": min(pointing),
            "pointing_angle_to_center_median": float(np.median(pointing)),
            "pointing_angle_to_center_max": max(pointing),
        },
        "r1_head_chain_urdf": {
            "path": urdf.name,
            "sha256": digest(urdf),
            **inspect_head_chain(urdf),
        },
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory with physics/ and episode/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--urdf", type=Path, default=find_default_urdf())
    args = parser.parse_args()
    result = analyze(args.run.resolve(), args.output.resolve(), args.urdf.resolve())
    print(json.dumps({
        "case": result["case"],
        "output": str(args.output.resolve()),
        "release_window": result["release_window"],
        "summary_deg": result["summary_deg"],
        "active_head_chain_joints": result["r1_head_chain_urdf"]["active_joint_names"],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()