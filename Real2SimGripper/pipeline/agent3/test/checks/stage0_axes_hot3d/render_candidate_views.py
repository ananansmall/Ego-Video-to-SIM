#!/usr/bin/env python3
"""Render a Stage 0 candidate from its recorded R1 q/base readback.

The four-view renderer consumes the same source frames and calibrated HOT3D
camera track as the baseline. Separate head and right-wrist movies use the R1
camera mounts in the robot model and the recorded q/base for every row.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import cv2
import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
for name in ("repo", "package", "poses", "source", "cameras", "out"):
    ap.add_argument(name, type=Path)
ap.add_argument("--trails", action="store_true", help="draw right target (black) and actual FK (red) paths")
ap.add_argument("--candidate-poses", type=Path,
                help="checked q/base/frame sibling; adds candidate-only masks such as left_preposition_mask")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

def repo_relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(a.repo.resolve()).as_posix()
    except ValueError:
        return path.as_posix()

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

s = runpy.run_path(str(a.repo / "pipeline/agent3/stage0/stage0_render.py"))
scene, robot = s["_build_scene"]()
g = json.loads((a.package / "geometry.json").read_text())
_, supports = s["build_world"](
    scene, SimpleNamespace(geometry=a.package / "geometry.json",
                           support_names=None, scene_asset_dir=None), None, None)
spec, = g["objects"].values()
actor = s["add_object"](scene, a.package / spec["mesh"],
                        a.package / spec["texture"] if spec.get("texture") else None)
with np.load(a.poses, allow_pickle=False) as archive:
    z = {key: archive[key] for key in archive.files}
if a.candidate_poses:
    with np.load(a.candidate_poses, allow_pickle=False) as archive:
        candidate = {key: archive[key] for key in archive.files}
    for key in ("frames", "q", "joint_names", "base"):
        np.testing.assert_array_equal(z[key], candidate[key])
    for key, value in candidate.items():
        if key not in z:
            z[key] = value
with np.load(a.cameras, allow_pickle=False) as archive:
    c = {key: archive[key] for key in archive.files}
frames = np.asarray(z["frames"], dtype=int)
q = np.asarray(z["q"], dtype=float)
base = np.asarray(z["base"], dtype=float)
assert np.array_equal(frames, np.arange(150))
assert q.shape == (len(frames), robot.dof) and base.shape == (len(frames), 3)
assert np.isfinite(q).all() and np.isfinite(base).all()
assert np.array_equal(frames, c["source_frames"])
assert c["T_world_camera"].shape == (len(frames), 4, 4)
assert c["K"].shape == (len(frames), 3, 3) and np.all(c["valid"])
assert sha256(a.source) == str(c["video_sha256"].item())
source = cv2.VideoCapture(str(a.source))
assert source.isOpened()
assert int(source.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames)
fps = float(source.get(cv2.CAP_PROP_FPS))
assert np.isfinite(fps) and fps > 0
source.release()

arms, torso, right_fingers, left = s["build_joint_indices"](robot)
selected = arms + torso
joints = robot.get_active_joints()
joint_names = np.asarray([joint.get_name() for joint in joints])
assert np.array_equal(z["joint_names"], joint_names)
limits = np.vstack([joint.get_limits()[0] for joint in joints])
right_arm_names = [joint_names[index] for index in arms]
left_arm_names = [joint_names[index] for index in left]
actual_right = np.empty((len(frames), 4, 4))
actual_left = np.empty_like(actual_right)
for i in frames:
    robot.set_root_pose(s["base_pose"](*base[i]))
    robot.set_qpos(q[i])
    p, R = s["bp"]._gripper_pad_fk(robot, "right", selected, q[i, selected])
    actual_right[i] = np.eye(4)
    actual_right[i, :3, :3], actual_right[i, :3, 3] = R, p
    p, R = s["bp"]._gripper_pad_fk(robot, "left", left, q[i, left])
    actual_left[i] = np.eye(4)
    actual_left[i, :3, :3], actual_left[i, :3, 3] = R, p
    actor.set_pose(s["pose"](z["object"][i]))
    scene.update_render()

def geodesic(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))

def axis_angle(A, B):
    dots = np.sum(A * B, axis=0)
    return np.degrees(np.arccos(np.clip(dots, -1, 1)))

def measured_errors(side):
    target = z[f"{side}_target"]
    fk = actual_right if side == "right" else actual_left
    valid = np.asarray(z[f"{side}_valid"], dtype=bool)
    position = np.linalg.norm(fk[:, :3, 3] - target[:, :3, 3], axis=1) * 1000
    orientation = np.array([geodesic(target[i, :3, :3].T @ fk[i, :3, :3])
                            for i in frames])
    axes = np.array([axis_angle(target[i, :3, :3], fk[i, :3, :3]) for i in frames])
    arm_indices = arms if side == "right" else left
    margin = np.degrees(np.minimum(q[:, arm_indices] - limits[arm_indices, 0],
                                   limits[arm_indices, 1] - q[:, arm_indices]))
    closest = np.argmin(margin, axis=1)
    return valid, position, orientation, axes, margin.min(axis=1), closest, arm_indices

fk_validation = {}
for side, actual in (("right", actual_right), ("left", actual_left)):
    recorded = np.asarray(z[f"{side}_fk"], dtype=float)
    valid_rows = np.isfinite(recorded).all(axis=(1, 2))
    if valid_rows.any():
        position_error = np.linalg.norm(recorded[valid_rows, :3, 3] - actual[valid_rows, :3, 3], axis=1)
        relative = recorded[valid_rows, :3, :3].transpose(0, 2, 1) @ actual[valid_rows, :3, :3]
        orientation_error = np.degrees(Rotation.from_matrix(relative).magnitude())
        assert np.allclose(recorded[valid_rows], actual[valid_rows], atol=2e-5), (
            side, float(position_error.max()), float(orientation_error.max()))
        fk_validation[side] = {
            "compared_rows": int(valid_rows.sum()),
            "max_position_difference_mm": float(position_error.max() * 1000),
            "max_orientation_difference_deg": float(orientation_error.max()),
        }
    else:
        fk_validation[side] = {"compared_rows": 0, "max_position_difference_mm": None,
                               "max_orientation_difference_deg": None}
z["right_fk"] = actual_right
z["left_fk"] = actual_left
verified_poses = a.out / "axis_poses_verified.npz"
np.savez_compressed(verified_poses, **z)

timing = g["provenance"]["grasp_release_evidence"]
onset = int(timing["grasp_onset_frame"])
place = int(timing.get("place_start_frame", 10**9))
release = int(timing["release_onset_frame"])
def phase(frame):
    return "Approach" if frame < onset else "Carry" if frame < place else "Place" if frame < release else "Withdraw"

metrics = {side: measured_errors(side) for side in ("right", "left")}
rows_path = a.out / "axis_frames.csv"
with rows_path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=[
        "source_frame", "phase", "right_valid", "right_fk_pos_mm", "right_fk_orientation_deg",
        "right_svd_to_fk_entry_deg", "right_svd_to_fk_closure_deg", "right_svd_to_fk_normal_deg",
        "right_closest_URDF_arm_joint", "right_min_arm_URDF_margin_deg",
        "left_valid", "left_fk_pos_mm", "left_fk_orientation_deg",
        "left_svd_to_fk_entry_deg", "left_svd_to_fk_closure_deg", "left_svd_to_fk_normal_deg",
        "left_closest_URDF_arm_joint", "left_min_arm_URDF_margin_deg"])
    writer.writeheader()
    for i, frame in enumerate(frames):
        row = {"source_frame": int(frame), "phase": phase(int(frame))}
        for side in ("right", "left"):
            valid, position, orientation, axes, margin, nearest, indices = metrics[side]
            row[f"{side}_valid"] = bool(valid[i])
            row[f"{side}_fk_pos_mm"] = float(position[i])
            row[f"{side}_fk_orientation_deg"] = float(orientation[i])
            for axis, axis_name in enumerate(("entry", "closure", "normal")):
                row[f"{side}_svd_to_fk_{axis_name}_deg"] = float(axes[i, axis])
            row[f"{side}_closest_URDF_arm_joint"] = str(joint_names[indices[nearest[i]]])
            row[f"{side}_min_arm_URDF_margin_deg"] = float(margin[i])
        writer.writerow(row)

# Head and right-wrist streams are rendered from this NPZ's root pose and full q.
import sapien.core as sapien
head_link = robot.find_link_by_name("zed_link")
head_mount = sapien.Pose([0, 0, 0], [.5, .5, -.5, .5])
head = scene.add_mounted_camera("candidate_head", head_link.entity, head_mount,
                                480, 270, np.deg2rad(68.99805528259), .001, 30.)
head.set_fovx(np.deg2rad(100.83704311108994))
head.set_fovy(np.deg2rad(68.99805528259))
wrist = scene.add_camera("candidate_right_wrist", 480, 360, np.deg2rad(88), .02, 100.)
right_gripper_link = robot.find_link_by_name("right_gripper_link")
camera_to_gripper = s["rg"].look_at_pose([.005, -.095, .085],
                                         [s["rg"].PAD_FWD, 0., -.012]).to_transformation_matrix()
head_path = a.out / "head.mp4"
wrist_path = a.out / "right_wrist.mp4"
snapshots = (28, 29, 117, 118)
with imageio.get_writer(head_path, fps=fps, macro_block_size=2) as head_writer, \
     imageio.get_writer(wrist_path, fps=fps, macro_block_size=2) as wrist_writer:
    for i, frame in enumerate(frames):
        robot.set_root_pose(s["base_pose"](*base[i]))
        robot.set_qpos(q[i])
        actor.set_pose(s["pose"](z["object"][i]))
        hand = right_gripper_link.get_entity_pose().to_transformation_matrix()
        wrist.entity.set_pose(sapien.Pose(hand @ camera_to_gripper))
        scene.update_render()
        head.take_picture()
        head_image = np.uint8(255 * np.clip(head.get_picture("Color")[:, :, :3], 0, 1))
        wrist.take_picture()
        wrist_image = np.uint8(255 * np.clip(wrist.get_picture("Color")[:, :, :3], 0, 1))
        head_image = s["tile_label"](head_image, f"R1 Head ZED | source F{int(frame):04d}")
        wrist_image = s["tile_label"](wrist_image, f"R1 Right wrist | source F{int(frame):04d}")
        head_writer.append_data(head_image)
        wrist_writer.append_data(wrist_image)
        if int(frame) in snapshots:
            cv2.imwrite(str(a.out / f"head_F{int(frame):03d}.png"), head_image)
            cv2.imwrite(str(a.out / f"right_wrist_F{int(frame):03d}.png"), wrist_image)

four_view_path = a.out / "four_view.mp4"
cmd = [sys.executable, str(a.repo / "pipeline/agent3/test/checks/stage0_axes_hot3d/render_axes.py"),
       str(a.repo), str(a.package), str(verified_poses), str(rows_path), str(a.source),
       str(a.cameras), str(four_view_path)]
if a.trails:
    cmd.append("--trails")
subprocess.run(cmd, check=True)

def verify_video(path):
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), path
    n = 0
    means = []
    snapshots = {int(frame): i for i, frame in enumerate(frames) if int(frame) in (28, 29, 117, 118)}
    while True:
        ok, image = capture.read()
        if not ok:
            break
        assert image.shape[0] > 0 and image.shape[1] > 0
        means.append(float(image.mean()))
        if n in snapshots:
            cv2.imwrite(str(a.out / f"{path.stem}_F{int(frames[n]):03d}.png"), image)
        n += 1
    output_fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    assert n == len(frames), (path, n, len(frames))
    assert min(means) > 1.0, (path, min(means))
    return {"frames_decoded": n, "fps": output_fps, "min_mean_pixel": min(means),
            "sha256": sha256(path), "bytes": path.stat().st_size}

output_media = {path.stem: {"path": repo_relative(path), **verify_video(path)}
                for path in (four_view_path, head_path, wrist_path)}
summary = {
    "input_poses": repo_relative(a.poses), "input_poses_sha256": sha256(a.poses),
    "candidate_poses": repo_relative(a.candidate_poses) if a.candidate_poses else None,
    "candidate_poses_sha256": sha256(a.candidate_poses) if a.candidate_poses else None,
    "verified_poses": repo_relative(verified_poses), "verified_poses_sha256": sha256(verified_poses),
    "source_video": repo_relative(a.source), "source_video_sha256": sha256(a.source),
    "source_cameras": repo_relative(a.cameras), "source_cameras_sha256": sha256(a.cameras),
    "camera_valid_rows": int(np.asarray(c["valid"], bool).sum()),
    "frame_count": len(frames), "source_frames": frames.tolist(), "fps": fps,
    "q_joint_count": robot.dof, "joint_names": joint_names.tolist(),
    "q_base_are_render_input": True,
    "fk_recomputed_from_q_base": True,
    "fk_validation": fk_validation,
    "reproduction_command": [
        "source pipeline/portable_env.sh",
        "$HOME/miniconda3/envs/robotwin_curobo/bin/python",
        "pipeline/agent3/test/checks/stage0_axes_hot3d/render_candidate_views.py",
        ".", repo_relative(a.package), repo_relative(a.poses), repo_relative(a.source),
        repo_relative(a.cameras), repo_relative(a.out),
        *(["--trails"] if a.trails else []),
        *(["--candidate-poses", repo_relative(a.candidate_poses)] if a.candidate_poses else []),
    ],
    "trajectory_overlay": ("same-camera right target black / actual-Q FK red" if a.trails else None),
    "camera_views": {
        "four_view": "render_axes.py; same-frame official upright source panels and calibrated HOT3D camera projection",
        "head": "R1 zed_link mount; calibrated model FOV",
        "right_wrist": "R1 right gripper camera extrinsic and model FOV",
    },
    "keyframe_source_frames": list(snapshots),
    "left_preposition_rows": int(np.asarray(z["left_preposition_mask"], bool).sum())
        if "left_preposition_mask" in z else 0,
    "outputs": output_media,
}
summary["input_package_geometry_sha256"] = sha256(a.package / "geometry.json")
(a.out / "render_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({"frames": len(frames), "fps": fps, "outputs": output_media,
                  "manifest": str(a.out / "render_manifest.json")}, indent=2))
