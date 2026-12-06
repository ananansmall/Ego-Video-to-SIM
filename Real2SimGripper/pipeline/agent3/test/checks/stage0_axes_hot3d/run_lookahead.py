#!/usr/bin/env python3
"""Lookahead-picked fixed or two-station dual-arm HOT3D kinematic replay.

This is a diagnostic under test/checks only. It never changes the frozen targets,
production solver, scale or acceptance limits.
"""
import argparse
import csv
import hashlib
import json
import math
import runpy
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("repo", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--mode", choices=("shared", "two-station"), default="shared")
ap.add_argument("--prepare-first-valid", action="store_true", help="Preposition the unobserved left arm to the first official dual-valid target; rows remain unobserved")
a = ap.parse_args()
repo, out = a.repo.resolve(), a.out.resolve()
before, after = out / "before", out / "after"
before.mkdir(parents=True, exist_ok=True)
after.mkdir(parents=True, exist_ok=True)

trace_path = repo / "outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/parent-svd/dual_stage0_trace.npz"
package = repo / "inputs/frozen/hot3d/package"
pair_path = package / "paired_targets.npz"
geometry_path = package / "geometry.json"
video_path = repo / "inputs/frozen/hot3d/hot3d_002078_214camera.mp4"
camera_video_path = repo / "outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/official_two_hands_upright.mp4"
camera_path = repo / "outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/upright_cameras.npz"
windows_path = repo / "inputs/agent3/hot3d-002078/windows/agile_windows.json"
baseline_dir = repo / "outputs/experiments/mobile-iteration-20261203/stage0-axes/hot3d"
baseline_path = baseline_dir / "axis_poses.npz"
baseline_csv = baseline_dir / "axis_frames.csv"
manifest_path = baseline_dir / "svd_preview_manifest.json"
episode_manifest_path = repo / "outputs/experiments/scale-bimanual-20261203/hot3d-002078/historical-bimanual-episode/evidence/agile_pair_manifest.json"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

windows_doc = json.loads(windows_path.read_text())
episode_manifest = json.loads(episode_manifest_path.read_text())
manifest = json.loads(manifest_path.read_text())
assert sha(video_path) == windows_doc["source_video_sha256"] == episode_manifest["source_video_sha256"]
assert sha(camera_video_path) == str(np.load(camera_path, allow_pickle=False)["video_sha256"].item())
assert sha(windows_path) == episode_manifest["window_spec_sha256"]
assert sha(trace_path) == manifest["stage0_sha256"]
assert sha(pair_path) == manifest["pair_sha256"]
trace = {k: v for k, v in np.load(trace_path, allow_pickle=False).items()}
pair = {k: v for k, v in np.load(pair_path, allow_pickle=False).items()}
A = {k: v for k, v in np.load(baseline_path, allow_pickle=False).items()}
frames = np.asarray(trace["src_frames"], int)
assert len(frames) == 150 and np.array_equal(frames, np.arange(150))
assert np.array_equal(frames, A["frames"]) and np.array_equal(frames, pair["src_frames"])
official = [(int(w["first_frame"]), int(w["last_frame"]), str(w["window_id"]))
            for w in windows_doc["windows"]]
assert official == [(26, 36, "pick"), (110, 120, "seat")]
assert np.array_equal(trace["T_world_pad"], A["right_target"])
assert np.array_equal(trace["T_world_pad_left"], A["left_target"], equal_nan=True)
assert np.array_equal(trace["left_pad_valid"], A["left_valid"])

# Preserve the exact published A artifacts and calibrated same-video cameras.
for src, dst in ((baseline_path, before / "axis_poses.npz"),
                 (baseline_csv, before / "axis_frames.csv"),
                 (camera_path, before / "upright_cameras.npz")):
    shutil.copy2(src, dst)
shutil.copy2(camera_path, after / "upright_cameras.npz")

render = runpy.run_path(str(repo / "pipeline/agent3/stage0/stage0_render.py"))
scene, robot = render["_build_scene"]()
geometry = json.loads(geometry_path.read_text())
_, supports = render["build_world"](
    scene, SimpleNamespace(geometry=geometry_path, support_names=None, scene_asset_dir=None), None, None)
support_geometry = {
    name: {**spec, **({"collision_mesh": str(geometry_path.parent / spec["collision_mesh"])}
                     if "collision_mesh" in spec else {})}
    for name, spec in supports.items()
}
sys_path = str(repo / "pipeline/agent3/stage2")
if sys_path not in __import__("sys").path:
    __import__("sys").path.insert(0, sys_path)
from contact_replay_policy import body_support_clearance
from station_search import solve_contact_stations
clearance = body_support_clearance(robot, support_geometry, float(geometry.get("support_height_m", .045)))

arm, torso, fingers, left = render["build_joint_indices"](robot)
selected = list(arm + torso + left)
joints = robot.get_active_joints()
names = [j.get_name() for j in joints]
assert names == [str(x) for x in A["joint_names"].tolist()]
actual_limits = np.vstack([joints[i].get_limits()[0] for i in selected])
solver_limits = np.vstack((actual_limits[:len(arm) + len(torso)], render["bp"]._limits("left")))
assert len(selected) == len(solver_limits) == 16
neutral = np.r_[np.asarray(render["rg"].R1_RIGHT_PARK, float), np.zeros(len(torso)),
                np.asarray(render["rg"].R1_LEFT_START, float)]
seed_right = np.asarray(geometry["ik_initial_arm_seed_rad"], float)[:len(arm) + len(torso)]
seed = np.r_[np.clip(seed_right, solver_limits[:10, 0], solver_limits[:10, 1]),
             np.clip(np.asarray(render["rg"].R1_LEFT_START, float),
                     solver_limits[10:, 0], solver_limits[10:, 1])]
baseline_q0 = A["q"][0].astype(float)
baseline_base0 = A["base"][0].astype(float)
assert seed.shape == neutral.shape == (16,)

# Use 3 observation subwindows per official interaction window. Station ranking
# uses all six centers and both observed hands, then holds each chosen station.
sample_windows = []
for begin, end, _ in official:
    edges = np.array_split(np.arange(begin, end + 1), 3)
    sample_windows.extend([chunk.astype(int) for chunk in edges if len(chunk)])
if a.mode == "shared":
    groups = [("shared", sample_windows)]
else:
    groups = [("pick_station", sample_windows[:3]), ("seat_station", sample_windows[3:])]

from stage0_spatial import head_ik_reference, load_source_cameras
source_poses, source_observed, camera_in_world = load_source_cameras(
    camera_path, frames, sha(camera_video_path))
robot.set_root_pose(render["base_pose"](*baseline_base0))
q = baseline_q0.copy()
q[selected] = neutral
robot.set_qpos(q)
head_T = robot.find_link_by_name("zed_link").get_pose().to_transformation_matrix()
head_ref = head_ik_reference(source_poses, source_observed, frames, float(trace["video_fps"]),
                             head_T, camera_in_world)
left_targets = [
    (trace["T_world_pad_left"][k, :3, 3], trace["T_world_pad_left"][k, :3, :3])
    if bool(trace["left_pad_valid"][k]) else None for k in range(len(frames))
]
route_ref = A["base"].astype(float).copy()
base_plan, station_seed_track, stations = solve_contact_stations(
    robot, render["base_pose"], render["bp"]._gripper_pad_fk, clearance,
    render["lrt"].torso_link_pitch, selected, solver_limits, seed, neutral, route_ref,
    trace["T_world_pad"], trace["T_world_object"], frames, groups, head_ref,
    source_poses, source_observed, left_targets, left)

if a.mode == "two-station":
    # station_search starts its transfer at F36 and ends at F110. Retiming below
    # keeps F36/F37 at the pick station and reaches the seat station by F109,
    # so the official F109->F110 lock boundary is stationary.
    path = np.asarray(stations[1]["incoming_path_se2"], float)
    path[:, 2] = np.unwrap(path[:, 2])
    weights = np.maximum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1) / .025,
                         np.abs(np.diff(path[:, 2])) / np.deg2rad(3.))
    minimum = np.ceil(weights).astype(int)
    move_start = official[0][1] + 1
    move_end = official[1][0] - 1
    available = move_end - move_start
    if minimum.sum() > available:
        raise RuntimeError(f"two-station route needs {int(minimum.sum())} bounded intervals, only {available}")
    allocation = minimum.copy()
    remainder = available - int(allocation.sum())
    if remainder:
        if weights.sum() <= 1e-12:
            allocation[0] += remainder
        else:
            extra = remainder * weights / weights.sum()
            whole = np.floor(extra).astype(int)
            allocation += whole
            left_over = remainder - int(whole.sum())
            order = np.argsort(-(extra - whole))
            allocation[order[:left_over]] += 1
    rows = [path[0].copy()]
    for segment, count in enumerate(allocation):
        u = np.arange(1, count + 1, dtype=float) / count
        rows.extend(path[segment] + u[:, None] * (path[segment + 1] - path[segment]))
    transfer = np.asarray(rows)
    assert len(transfer) == available + 1
    base_plan = np.tile(np.asarray(stations[0]["base"], float), (len(frames), 1))
    base_plan[move_start:move_end + 1] = transfer
    base_plan[move_end + 1:] = np.asarray(stations[1]["base"], float)
else:
    base_plan = np.tile(np.asarray(stations[0]["base"], float), (len(frames), 1))
base_plan[:, 2] = np.unwrap(base_plan[:, 2])

# Optional bounded initial-state comparison: use the first row where both
# hands are officially valid as an exact, non-contact preposition target for the
# invisible left arm. It is a planning target on F0..F(first_both-1), not an
# observation; scoring continues to use the original validity mask.
first_both = int(np.flatnonzero(trace["hand_observed"] & trace["left_pad_valid"])[0])
preposition_rows = np.zeros(len(frames), bool)
initial_branch = station_seed_track[0]
prep_pose = None
prep_solve_error = None
if a.prepare_first_valid:
    prep_target = left_targets[first_both]
    prep_row = render["lrt"].solve_wbc_track(
        robot, "right", selected, solver_limits, np.asarray([base_plan[first_both, 0]]),
        np.asarray([base_plan[first_both, 1]]),
        [(trace["T_world_pad"][first_both, :3, 3], trace["T_world_pad"][first_both, :3, :3])],
        trace["T_world_pad"][first_both:first_both + 1, :3, 3], render["base_pose"],
        render["bp"]._gripper_pad_fk, ref_yaw=np.asarray([base_plan[first_both, 2]]),
        initial_seed=np.r_[0., 0., 0., station_seed_track[first_both]],
        base_range=.35, yaw_max=np.pi, n_local=0, n_rand=0, max_nfev=70, escape_n=0,
        optimize_continuity=True, w_pos=42., w_ori=2., w_base=.4, w_yaw=.15,
        w_cont=.35, w_bcont=1., q_neutral=neutral, acceleration_weight=.3,
        base_step_max=.025, yaw_step_max=3., joint_step_max=10.,
        torso_pitch=np.radians([12., 16., 18.]), torso_soft_env=True,
        torso_soft_tilt_weight=2., torso_swing_weight=1., torso_yaw_weight=1.,
        secondary_tgt=[prep_target], base_hold_profile=np.zeros((1, 2)),
        base_range_profile=np.zeros(1), w_base_hold=1., freeze_base_offsets=True)
    prep_pose = prep_row[1][0].copy()
    prep_solve_error = {"worst_position_mm": float(prep_row[2][0]), "worst_orientation_deg": float(prep_row[3][0])}
    initial_branch = prep_pose
    preposition_rows[:first_both] = True
secondary = [
    ((trace["T_world_pad_left"][k, :3, 3], trace["T_world_pad_left"][k, :3, :3])
     if bool(trace["left_pad_valid"][k]) else
     (left_targets[first_both] if a.prepare_first_valid and k < first_both else None))
    for k in range(len(frames))
]
result = render["lrt"].solve_wbc_track(
    robot, "right", selected, solver_limits, base_plan[:, 0], base_plan[:, 1],
    [(T[:3, 3], T[:3, :3]) for T in trace["T_world_pad"]],
    trace["T_world_pad"][:, :3, 3], render["base_pose"], render["bp"]._gripper_pad_fk,
    ref_yaw=base_plan[:, 2], initial_seed=np.r_[0., 0., 0., initial_branch],
    base_range=.35, yaw_max=np.pi, n_local=0, n_rand=0, max_nfev=70, escape_n=0,
    optimize_continuity=True, w_pos=42., w_ori=2., w_base=.4, w_yaw=.15,
    w_cont=.35, w_bcont=1., q_neutral=neutral, acceleration_weight=.3,
    base_step_max=.025, yaw_step_max=3., joint_step_max=10.,
    torso_pitch=np.radians([12., 16., 18.]), torso_soft_env=True,
    torso_soft_tilt_weight=2., torso_swing_weight=1., torso_yaw_weight=1.,
    secondary_tgt=secondary, base_hold_profile=np.zeros((len(frames), 2)),
    base_range_profile=np.zeros(len(frames)), w_base_hold=1., freeze_base_offsets=True)
base, arm_track, solver_pos, solver_ori = result
assert base.shape == base_plan.shape and arm_track.shape == (len(frames), len(selected))
if np.max(np.abs(base - base_plan)) > 1e-5:
    raise RuntimeError("WBC did not preserve the preplanned locked base route")

# Reconstruct the same full-q and axes schema used by A.
q_full = np.empty_like(A["q"], dtype=np.float64)
right_fk = np.empty_like(A["right_fk"], dtype=float)
left_fk = np.empty_like(A["left_fk"], dtype=float)
right_mech = np.empty_like(A["right_mech"], dtype=float)
left_mech = np.empty_like(A["left_mech"], dtype=float)
grip_names = {name: i for i, name in enumerate(names)}
right_fingers = [grip_names[f"right_gripper_finger_joint{i}"] for i in (1, 2)]
left_fingers = [grip_names[f"left_gripper_finger_joint{i}"] for i in (1, 2)]
for k in range(len(frames)):
    q_full[k] = A["q"][k].astype(float)
    q_full[k, selected] = arm_track[k]
    q_full[k, right_fingers] = trace["grip"][k]
    if bool(trace["left_pad_valid"][k]):
        q_full[k, left_fingers] = trace["grip_left"][k]
    robot.set_root_pose(render["base_pose"](*base[k]))
    robot.set_qpos(q_full[k])
    for side, fk, mech in (("right", right_fk, right_mech), ("left", left_fk, left_mech)):
        p, R = render["bp"]._gripper_pad_fk(robot, side, selected, arm_track[k])
        fk[k] = np.eye(4)
        fk[k, :3, :3], fk[k, :3, 3] = R, p
        p1 = robot.find_link_by_name(f"{side}_gripper_finger_link1").get_entity_pose().p
        p2 = robot.find_link_by_name(f"{side}_gripper_finger_link2").get_entity_pose().p
        mech[k] = (p2 - p1) * (1 if side == "right" else -1)
        mech[k] /= max(np.linalg.norm(mech[k]), 1e-12)

B = {key: value.copy() for key, value in A.items()}
B["q"] = q_full.astype(np.float32)
B["base"] = base.copy()
B["right_fk"], B["left_fk"] = right_fk, left_fk
B["right_mech"], B["left_mech"] = right_mech, left_mech
np.savez_compressed(after / "axis_poses.npz", **B)
np.savez_compressed(after / "candidate_poses.npz", frames=frames, q=B["q"], joint_names=B["joint_names"],
                    base=base, right_target=B["right_target"], left_target=B["left_target"],
                    right_fk=right_fk, left_fk=left_fk, right_valid=B["right_valid"], left_valid=B["left_valid"],
                    left_preposition_mask=preposition_rows)
np.savez_compressed(after / "commands.npz", frames=frames, q=B["q"], joint_names=B["joint_names"],
                    base=base, selected=np.asarray(selected), selected_joint_names=np.asarray([names[i] for i in selected]),
                    arm_track=arm_track, preplanned_base=base_plan, left_preposition_mask=preposition_rows, solver_position_error_mm=solver_pos,
                    solver_orientation_error_deg=solver_ori)

# Explicit timed pre-roll from the published A F0 state to B F0. Source task time
# begins at zero after this preparatory movement; every interpolation is rate bounded.
delta_q = arm_track[0] - A["q"][0, selected]
dyaw = float(np.arctan2(np.sin(base[0, 2] - baseline_base0[2]), np.cos(base[0, 2] - baseline_base0[2])))
dxy = base[0, :2] - baseline_base0[:2]
nsteps = int(max(1, np.ceil(np.max(np.abs(np.degrees(delta_q))) / 10.),
                    np.ceil(np.linalg.norm(dxy) / .025), np.ceil(abs(np.degrees(dyaw)) / 3.)))
pre_q = np.tile(A["q"][0].astype(float), (nsteps + 1, 1))
pre_base = np.tile(baseline_base0, (nsteps + 1, 1))
for j, u in enumerate(np.linspace(0., 1., nsteps + 1)):
    pre_q[j, selected] = A["q"][0, selected] + u * delta_q
    pre_q[j, right_fingers] = A["q"][0, right_fingers] + u * (q_full[0, right_fingers] - A["q"][0, right_fingers])
    pre_q[j, left_fingers] = A["q"][0, left_fingers] + u * (q_full[0, left_fingers] - A["q"][0, left_fingers])
    pre_base[j, :2] = baseline_base0[:2] + u * dxy
    pre_base[j, 2] = baseline_base0[2] + u * dyaw
pre_times = np.linspace(-nsteps / float(trace["video_fps"]), 0., nsteps + 1)
np.savez_compressed(after / "pre_roll.npz", time_s=pre_times, base=pre_base,
                    q=pre_q.astype(np.float32), joint_names=A["joint_names"],
                    from_source_frame=np.full(nsteps + 1, -1, int), to_source_frame=0,
                    start_state="published_A_F0", end_state="B_F0")

# Full per-row errors, margins, steps, base lock/boundary checks and body/support proxy clearance.
def angle_deg(R0, R1):
    # acos(trace) loses small nonzero rotations when the cosine rounds to 1.
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(np.asarray(R0).T @ np.asarray(R1)).as_rotvec())))
def wrap(a):
    return float(np.arctan2(np.sin(a), np.cos(a)))
def side_error(k, fk, target):
    return (float(np.linalg.norm(fk[k, :3, 3] - target[k, :3, 3]) * 1000.),
            angle_deg(target[k, :3, :3], fk[k, :3, :3]))
pos_r = np.full(len(frames), np.nan); ori_r = np.full(len(frames), np.nan)
pos_l = np.full(len(frames), np.nan); ori_l = np.full(len(frames), np.nan)
for k in range(len(frames)):
    if trace["hand_observed"][k]:
        pos_r[k], ori_r[k] = side_error(k, right_fk, trace["T_world_pad"][k:k+1] if False else trace["T_world_pad"])
    if trace["left_pad_valid"][k]:
        pos_l[k] = np.linalg.norm(left_fk[k, :3, 3] - trace["T_world_pad_left"][k, :3, 3]) * 1000.
        ori_l[k] = angle_deg(trace["T_world_pad_left"][k, :3, :3], left_fk[k, :3, :3])
limits_margin = np.minimum(arm_track - actual_limits[:, 0], actual_limits[:, 1] - arm_track)
solver_margin = np.minimum(arm_track - solver_limits[:, 0], solver_limits[:, 1] - arm_track)
joint_step = np.vstack([np.zeros(len(selected)), np.diff(arm_track, axis=0)])
joint_step_deg = np.degrees(np.abs(joint_step))
base_step_xy = np.r_[0., np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1)] * 1000.
base_step_yaw = np.r_[0., np.abs(np.degrees([wrap(x) for x in np.diff(base[:, 2])]))]
finger_step = np.vstack([np.zeros(4), np.diff(q_full[:, right_fingers + left_fingers], axis=0)])
clearance_mm = np.empty(len(frames))
for k in range(len(frames)):
    robot.set_root_pose(render["base_pose"](*base[k]))
    robot.set_qpos(q_full[k])
    clearance_mm[k] = float(clearance().min() * 1000.)

# Verify pre-roll + frame steps and explicit source boundary/hold rows.
pre_step_deg = np.degrees(np.abs(np.diff(pre_q[:, selected], axis=0)))
pre_base_xy = np.linalg.norm(np.diff(pre_base[:, :2], axis=0), axis=1) * 1000.
pre_base_yaw = np.abs(np.degrees(np.diff(pre_base[:, 2])))
lock_rows = np.zeros(len(frames), bool)
lock_rows = np.zeros(len(frames), bool)
window_lock_drift = {}
for begin, end, wid in official:
    row_lock = np.zeros(len(frames), bool)
    row_lock[max(0, begin - 1):end + 1] = True
    lock_rows |= row_lock
    window_lock_drift[wid] = {
        "translation_mm": float(np.linalg.norm(base[row_lock, :2] - base[np.flatnonzero(row_lock)[0], :2], axis=1).max(initial=0.) * 1000.),
        "yaw_deg": float(np.abs(np.degrees([wrap(y - base[np.flatnonzero(row_lock)[0], 2]) for y in base[row_lock, 2]])).max(initial=0.)),
    }
joint_delta_max = joint_step_deg.max(axis=1)
nearest = np.argmin(limits_margin, axis=1)
rows = []
for k, frame in enumerate(frames):
    rows.append({
        "source_frame": int(frame), "right_valid": bool(trace["hand_observed"][k]),
        "left_valid": bool(trace["left_pad_valid"][k]), "left_preposition": bool(preposition_rows[k]), "station_mode": a.mode,
        "base_x_m": float(base[k, 0]), "base_y_m": float(base[k, 1]), "base_yaw_rad": float(base[k, 2]),
        "right_position_error_mm": pos_r[k], "right_orientation_error_deg": ori_r[k],
        "left_position_error_mm": pos_l[k], "left_orientation_error_deg": ori_l[k],
        "max_joint_step_deg": float(joint_delta_max[k]), "max_joint_step_name": names[selected[int(np.argmax(joint_step_deg[k]))]],
        "right_arm_min_URDF_margin_deg": float(np.degrees(limits_margin[k, :6].min())),
        "torso_min_URDF_margin_deg": float(np.degrees(limits_margin[k, 6:10].min())),
        "left_arm_min_URDF_margin_deg": float(np.degrees(limits_margin[k, 10:].min())),
        "all_min_solver_margin_deg": float(np.degrees(solver_margin[k].min())),
        "body_support_proxy_clearance_mm": float(clearance_mm[k]),
        "base_translation_step_mm": float(base_step_xy[k]), "base_yaw_step_deg": float(base_step_yaw[k]),
        "right_finger_step_max_m": float(np.max(np.abs(finger_step[k, :2]))),
        "left_finger_step_max_m": float(np.max(np.abs(finger_step[k, 2:]))),
        "interaction_lock_row": bool(lock_rows[k]),
    })
with (after / "metrics.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)

# Keep A's axis CSV columns and refresh the B FK/base/limit fields; append explicit B-step and error fields.
with baseline_csv.open(newline="") as f:
    baseline_rows = list(csv.DictReader(f))
header = list(baseline_rows[0])
extra = ["B_max_joint_step_deg", "B_max_joint_step_name", "B_base_translation_step_mm",
         "B_base_yaw_step_deg", "B_interaction_lock_row", "B_right_position_error_mm",
         "B_right_orientation_error_deg", "B_left_position_error_mm", "B_left_orientation_error_deg",
         "B_body_support_proxy_clearance_mm"]
header.extend(extra)
index_by_name = {name: i for i, name in enumerate(names)}
for k, row in enumerate(baseline_rows):
    row.update({
        "base_yaw_deg": str(np.degrees(base[k, 2])),
        "mechanical_margin_deg": str(np.degrees(limits_margin[k].min())),
        "solver_margin_deg": str(np.degrees(solver_margin[k].min())),
        "right_fk_pos_mm": str(pos_r[k]), "right_fk_orientation_deg": str(ori_r[k]),
        "left_fk_pos_mm": str(pos_l[k]), "left_fk_orientation_deg": str(ori_l[k]),
        "B_max_joint_step_deg": str(joint_delta_max[k]),
        "B_max_joint_step_name": names[selected[int(np.argmax(joint_step_deg[k]))]],
        "B_base_translation_step_mm": str(base_step_xy[k]),
        "B_base_yaw_step_deg": str(base_step_yaw[k]),
        "B_interaction_lock_row": str(bool(lock_rows[k])),
        "B_right_position_error_mm": str(pos_r[k]),
        "B_right_orientation_error_deg": str(ori_r[k]),
        "B_left_position_error_mm": str(pos_l[k]),
        "B_left_orientation_error_deg": str(ori_l[k]),
        "B_left_preposition_row": str(bool(preposition_rows[k])),
        "B_body_support_proxy_clearance_mm": str(clearance_mm[k]),
    })
    for group, sl in (("right", slice(0, 6)), ("torso", slice(6, 10)), ("left", slice(10, 16))):
        indices = selected[sl]
        for j, qidx in enumerate(indices, 1):
            row[f"{group}_arm_joint{j}_rad" if group != "torso" else f"torso_joint{j}_rad"] = str(arm_track[k, sl][j-1])
            row[f"{group}_arm_joint{j}_URDF_margin_deg" if group != "torso" else f"torso_joint{j}_URDF_margin_deg"] = str(np.degrees(limits_margin[k, sl][j-1]))
with (after / "axis_frames.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
    writer.writeheader(); writer.writerows(baseline_rows)

def stats(values, mask):
    x = np.asarray(values)[np.asarray(mask, bool)]
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)),
            "max": float(np.max(x))} if len(x) else {"n": 0, "p50": None, "p95": None, "max": None}
window_metrics = {}
for begin, end, window_id in official:
    mask = (frames >= begin) & (frames <= end)
    window_metrics[window_id] = {}
    for side, pos, ori in (("right", pos_r, ori_r), ("left", pos_l, ori_l)):
        valid = np.isfinite(pos) & mask
        window_metrics[window_id][side] = {"position_mm": stats(pos, valid), "orientation_deg": stats(ori, valid)}
event_frames = {29: "pick_event", 118: "seat_event"}
event_metrics = {str(k): {"label": label, "right": {"position_mm": float(pos_r[k]), "orientation_deg": float(ori_r[k])},
                          "left": {"position_mm": float(pos_l[k]), "orientation_deg": float(ori_l[k])}}
                 for k, label in event_frames.items()}
key_frames = {k: {"right": {"position_mm": float(pos_r[k]), "orientation_deg": float(ori_r[k])},
                  "left": {"position_mm": float(pos_l[k]), "orientation_deg": float(ori_l[k])}}
              for k in sorted({first_both, official[1][0]})}
summary = {
    "clip": "HOT3D 002078", "mode": a.mode, "prepare_first_valid": bool(a.prepare_first_valid), "first_dual_valid_frame": first_both, "preposition_rows": np.flatnonzero(preposition_rows).tolist(), "frames": [int(frames[0]), int(frames[-1])], "tested_rows": len(frames),
    "official_interaction_windows": [{"id": wid, "frames_inclusive": [b, e]} for b, e, wid in official],
    "boundary_rows_checked": [f"F{official[0][0]-1}->F{official[0][0]}", f"F{official[1][0]-1}->F{official[1][0]}"], "event_rows": event_metrics, "first_dual_valid_and_second_window_start": key_frames,
    "inputs_sha256": {
        "trace": sha(trace_path), "pair": sha(pair_path), "geometry": sha(geometry_path),
        "raw_source_video": sha(video_path), "camera_reference_video": sha(camera_video_path), "official_windows": sha(windows_path),
        "published_A_axes": sha(baseline_path), "official_camera_arrays": sha(camera_path),
        "comparison_manifest_pair": episode_manifest["pair_sha256"],
    },
    "candidate_selection": stations,
    "candidate_selection_rule": "one station per mode, ranked before replay over six subwindow centers; both observed hands are fitted simultaneously; no per-frame base reselection",
    "solver": {"path": "existing station_search.solve_contact_stations + stage0_render.solve_facing_preflight's lrt.solve_wbc_track",
               "base_plan_is_fixed": True, "base_hold_profile_range_m": 0.0,
               "joint_step_max_deg": 10., "base_step_max_m": 0.025, "yaw_step_max_deg": 3.,
               "hand_weights": {"position": 42., "orientation": 2.},
               "left_unobserved_prefix": ("official first-dual-valid target used as a non-contact preposition objective; validity remains false" if a.prepare_first_valid else "secondary target omitted; posture initialized by the interaction-window branch")},
    "pre_roll": {"start": "published A F0", "end": "B F0", "steps": nsteps,
                 "duration_s": float(pre_times[-1] - pre_times[0]),
                 "max_joint_step_deg": float(pre_step_deg.max(initial=0.)),
                 "max_base_translation_step_mm": float(pre_base_xy.max(initial=0.)),
                 "max_base_yaw_step_deg": float(pre_base_yaw.max(initial=0.))},
    "boundary_checks": {
        f"F{official[0][0]-1}_to_F{official[0][0]}": {"base_translation_mm": float(base_step_xy[official[0][0]]), "base_yaw_deg": float(base_step_yaw[official[0][0]]),
                       "max_joint_step_deg": float(joint_delta_max[official[0][0]]), "max_joint_step_name": names[selected[int(np.argmax(joint_step_deg[official[0][0]]))]]},
        f"F{official[1][0]-1}_to_F{official[1][0]}": {"base_translation_mm": float(base_step_xy[official[1][0]]), "base_yaw_deg": float(base_step_yaw[official[1][0]]),
                         "max_joint_step_deg": float(joint_delta_max[official[1][0]]),
                         "max_joint_step_name": names[selected[int(np.argmax(joint_step_deg[official[1][0]]))]]},
    },
    "full_timeline": {
        "right_position_mm": stats(pos_r, np.isfinite(pos_r)), "right_orientation_deg": stats(ori_r, np.isfinite(ori_r)),
        "left_position_mm": stats(pos_l, np.isfinite(pos_l)), "left_orientation_deg": stats(ori_l, np.isfinite(ori_l)),
        "max_joint_step_deg": float(joint_delta_max.max()),
        "max_joint_step_name": names[selected[int(np.argmax(joint_step_deg.max(axis=0)))]],
        "max_base_translation_step_mm": float(base_step_xy.max()), "max_base_yaw_step_deg": float(base_step_yaw.max()),
        "interaction_window_base_drift_by_window": window_lock_drift,
        "interaction_window_max_base_drift_mm": float(max(x["translation_mm"] for x in window_lock_drift.values())),
        "interaction_window_max_base_yaw_drift_deg": float(max(x["yaw_deg"] for x in window_lock_drift.values())),
        "min_all_joint_URDF_margin_deg": float(np.degrees(limits_margin.min())),
        "min_solver_margin_deg": float(np.degrees(solver_margin.min())),
        "min_body_support_proxy_clearance_mm": float(clearance_mm.min()),
    },
    "window_metrics": window_metrics,
    "gates": {
        "position_p95_max_mm": [30., 60.], "orientation_p95_max_deg": [12., 25.],
        "per_window": {wid: {side: {
            "position_pass": (window_metrics[wid][side]["position_mm"]["p95"] <= 30. and
                              window_metrics[wid][side]["position_mm"]["max"] <= 60.),
            "orientation_pass": (window_metrics[wid][side]["orientation_deg"]["p95"] <= 12. and
                                 window_metrics[wid][side]["orientation_deg"]["max"] <= 25.),
        } for side in ("right", "left")} for wid in window_metrics},
    },
    "self_collision": "not evaluated here; delegated to media_checks on candidate_poses.npz",
    "first_dual_valid_pose": ({"frame": first_both, "single_pose_joint_configuration_rad": prep_pose.tolist()} if a.prepare_first_valid else None),
    "outputs": {name: name for name in
                ("axis_poses.npz", "candidate_poses.npz", "commands.npz", "axis_frames.csv",
                 "metrics.csv", "pre_roll.npz", "upright_cameras.npz")},
}
if a.prepare_first_valid:
    unprepared_path = repo / "outputs/experiments/bimanual-lookahead-20261203/hot3d/two-station/after/selection.json"
    if unprepared_path.is_file():
        unprepared = json.loads(unprepared_path.read_text())
        def find_frame_metric(frame):
            with (unprepared_path.parent / "metrics.csv").open(newline="") as f:
                for row in csv.DictReader(f):
                    if int(row["source_frame"]) == frame:
                        return {side: {metric: float(row[f"{side}_{metric}"])
                                       for metric in ("position_error_mm", "orientation_error_deg")}
                                for side in ("right", "left")}
        comparison = {}
        for frame in sorted({first_both, official[1][0]}):
            new = key_frames[frame]
            old = find_frame_metric(frame)
            comparison[str(frame)] = {"unprepared": old, "prepared": new,
                "delta_prepared_minus_unprepared": {side: {
                    "position_mm": new[side]["position_mm"] - old[side]["position_error_mm"],
                    "orientation_deg": new[side]["orientation_deg"] - old[side]["orientation_error_deg"]}
                    for side in ("right", "left")}}
        summary["preposition_effect_vs_unprepared_two_station"] = comparison
(after / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
