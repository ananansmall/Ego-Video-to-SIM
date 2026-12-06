"""Derive a front-to-rear station test from the frozen cup fixture."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "pipeline/shared"))
from robotwin_r1_duck_grasp import PAD_FWD

# Right arm standby fixture, verified in FK with the elbow below the shoulder.
STANDBY_RIGHT_RAD = np.array([1.45, .08, -2.95, 0., .2, 0.])


def ease(n):
    t = np.linspace(0, 1, n)
    return t**3 * (10 - 15*t + 6*t*t)


def joint_space_bridge(target, base_pose):
    """Plan the robot's approach from its standby configuration to a derived target."""
    model = pin.buildModelFromUrdf(str(
        ROOT / "third_party/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf"))
    fk = model.createData()
    neutral = pin.neutral(model)
    for k, value in enumerate(STANDBY_RIGHT_RAD, 1):
        neutral[model.joints[model.getJointId(f"right_arm_joint{k}")].idx_q] = value
    # A joint-space bridge yields reachable wrist inputs along the whole approach.
    frame = model.getFrameId("right_gripper_link")
    axes = [model.joints[model.getJointId(f"{chain}_joint{k}")].idx_q
            for chain, count in (("right_arm", 6), ("torso", 4)) for k in range(1, count+1)]
    world_r = Rotation.from_euler("z", base_pose[2]).as_matrix()
    world_t = np.r_[base_pose[:2], 0.]
    q = neutral.copy()

    def wrist_pose(joints):
        q[axes] = joints
        pin.framesForwardKinematics(model, fk, q)
        link = fk.oMf[frame]
        pose = np.eye(4)
        pose[:3, :3] = world_r @ link.rotation
        pose[:3, 3] = world_r @ (link.translation + PAD_FWD*link.rotation[:, 0]) + world_t
        return pose

    def residual(joints):
        pose = wrist_pose(joints)
        return np.r_[42.*(pose[:3, 3]-target[:3, 3]),
                     4.*pin.log3(target[:3, :3].T @ pose[:3, :3]),
                     .75*joints[6:], .12*(joints[:6]-STANDBY_RIGHT_RAD)]

    lo, hi = model.lowerPositionLimit[axes]+.04, model.upperPositionLimit[axes]-.04
    # Elbow-down seed for this designed pre-grasp waypoint.
    seed = np.array([2.1, .08, -3.23, -2.62, 1.43, -.38, 0., .1, -.15, .47])
    end = least_squares(residual, np.clip(seed, lo+1e-6, hi-1e-6),
                        bounds=(lo, hi), max_nfev=180).x
    wrist_error = np.linalg.norm(wrist_pose(end)[:3, 3]-target[:3, 3])
    if wrist_error > .002:
        raise ValueError(f"Pre-grasp bridge misses its waypoint by {1000*wrist_error:.2f} mm")
    advance = np.r_[np.zeros(12), ease(48)]
    approach = np.array([wrist_pose(neutral[axes] + u*(end-neutral[axes])) for u in advance])

    return approach


def build(source, output, table_spacing_m=2.60, rear_height_delta_m=0.):
    if (not np.isfinite([table_spacing_m, rear_height_delta_m]).all()
            or table_spacing_m <= 0.):
        raise ValueError("table spacing must be positive and height offset finite")
    geometry = json.loads((source / "geometry.json").read_text())
    with np.load(source / "hand_targets.npz", allow_pickle=False) as bundle:
        data = dict(bundle)
    supports = geometry["supports"]
    front_center = supports["table_front"]["center"]
    rear_center = supports["table_rear"]["center"]
    mid_y = (front_center[1] + rear_center[1]) / 2
    front_shift = mid_y + table_spacing_m / 2 - front_center[1]
    rear_shift = mid_y - table_spacing_m / 2 - rear_center[1]
    front_center[1] += front_shift
    rear_center[1] += rear_shift
    rear_center[2] += rear_height_delta_m
    if rear_center[2] <= geometry["support_height_m"]:
        raise ValueError("rear tabletop must be above the ground")
    pad, cup, base = (data[k] for k in ("T_world_pad", "T_world_object", "base_reference_se2"))
    phase = data["phase"].astype(str)
    grip = data["grip_aperture_m"]
    turn = np.flatnonzero(phase == "turn")
    front, back = turn[0], turn[-1] + 1
    for seq in (pad, cup):
        seq[:front, 1, 3] += front_shift
        seq[back:, 1, 3] += rear_shift
        seq[back:, 2, 3] += rear_height_delta_m
    base[:front, 1] += front_shift
    base[back:, 1] += rear_shift

    approach = joint_space_bridge(pad[0], base[0])

    # Carry the original lifted pose relative to the base as it turns, then translate
    # to the new station. Keep the feet fixed throughout close/lift/lower/release.
    # Headroom for source-clock retiming and the 3 degree adjacent-command limit.
    yaw_advance = ease(140)
    station_offset = base[back, :2] - base[front-1, :2]
    travel_m = float(np.linalg.norm(station_offset))
    nominal_step_m = 1.10 / 163
    travel_advance = ease(max(164, int(np.ceil(travel_m / nominal_step_m)) + 1))
    rotation = Rotation.from_euler("z", np.pi*yaw_advance)
    poses = np.repeat(base[front-1:front], len(rotation)+len(travel_advance), axis=0)
    poses[:len(rotation), 2] += np.pi*yaw_advance
    poses[len(rotation):, 2] += np.pi
    poses[len(rotation):, :2] += travel_advance[:, None] * station_offset
    delta = Rotation.from_euler("z", poses[:, 2]-poses[0, 2])
    lifted = []
    for seq in (pad, cup):
        track = np.repeat(seq[front-1:front], len(poses), axis=0)
        track[:, :3, :3] = delta.as_matrix() @ track[:, :3, :3]
        track[:, :3, 3] = delta.apply(seq[front-1, :3, 3]-np.r_[poses[0, :2], 0.])
        track[:, :2, 3] += poses[:, :2]
        track[len(rotation):, 2, 3] += travel_advance * rear_height_delta_m
        lifted.append(track)

    # Give the release controller a stationary supported interval and 1 s of clean tail.
    settle_tail = 35
    def extend(rows, prefix, carry):
        return np.concatenate((prefix, rows[:front], carry, rows[back:],
                               np.repeat(rows[-1:], settle_tail, axis=0)))
    n_approach = len(approach)
    output.mkdir(parents=True)
    np.savez_compressed(output / "hand_targets.npz",
        T_world_pad=extend(pad, approach, lifted[0]),
        T_world_object=extend(cup, np.repeat(cup[:1], n_approach, axis=0), lifted[1]),
        base_reference_se2=extend(base, np.repeat(base[:1], n_approach, axis=0), poses),
        phase=extend(phase, np.full(n_approach, "approach"), np.full(len(poses), "turn")),
        grip_aperture_m=extend(grip, np.full(n_approach, grip[0]), np.full(len(poses), grip[front-1])),
        video_fps=data["video_fps"], right_start_rad=STANDBY_RIGHT_RAD)
    for key in ("mesh", "collision_mesh", "texture"):
        asset = geometry["objects"]["cup_synthetic"][key]
        shutil.copy2(source / asset, output / asset)
    (output / "geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--table-spacing-m", type=float, default=2.60)
    parser.add_argument("--rear-height-delta-m", type=float, default=0.)
    args = parser.parse_args()
    build(args.source, args.output, args.table_spacing_m, args.rear_height_delta_m)
