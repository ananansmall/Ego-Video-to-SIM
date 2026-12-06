"""Compare allowing the left arm to compensate vs holding its joints at measured angles."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from check_release_view_ik import URDF

OPTICAL_MOUNT = pin.SE3(Rotation.from_quat([0.5, -0.5, 0.5, 0.5]).as_matrix(), np.zeros(3))


def angle(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))


def compare(episode, request_deg, lead_seconds):
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    names = list(model.names)[1:]
    links = [model.getFrameId(n) for n in ("left_gripper_link", "right_gripper_link", "zed_link")]
    with h5py.File(episode) as h:
        order = h["state/joint_names"].asstr()[:].tolist()
        joints = h["state/q_actual"][:][:, [order.index(n) for n in names]]
        bases = h["state/base_world_se2"][:]
        objects = h["object/T_world_object"][:, :3, 3]
        cameras = h["vision/T_world_head_sapien"][:]
        # Authorization comes from the frozen replay; lead-in uses offline knowledge.
        rows = np.flatnonzero(h["events/authorized_release"][:])
        frames = h["timeline/execution_frame"][:]
        source = h["timeline/source_video_frame"][:]
        times = h["timeline/sim_time_s"][:]
        identity = {key: str(h.attrs[key]) for key in ("episode_id", "pair_sha256", "trace_sha256")}
    if not rows.size or not 0 < request_deg < 180:
        raise ValueError("expected a release window and a gaze step between 0 and 180 degrees")
    if not np.isfinite(lead_seconds) or lead_seconds < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("expected a nonnegative lead time and strictly increasing simulation clock")
    authorized = set(rows.tolist())
    progress = {int(i): 1. for i in rows}
    starts = rows[np.r_[True, np.diff(rows) != 1]]
    for start in starts:
        if lead_seconds:
            ramp = np.flatnonzero((times >= times[start]-lead_seconds) & (times < times[start]))
            for i in ramp:
                progress[int(i)] = max(progress.get(int(i), 0.),
                                       1. - (times[start] - times[i]) / lead_seconds)
    results = []
    previous_row = None
    previous_solution = None
    reference_mount = None
    head_pose_convention = None
    for i in sorted(progress):
        nominal = joints[i]
        def poses(q):
            pin.framesForwardKinematics(model, data, q)
            return [data.oMf[k].copy() for k in links]

        left, right, head = poses(nominal)
        base = pin.SE3(Rotation.from_euler("z", bases[i, 2]).as_matrix(), np.r_[bases[i, :2], 0])
        point = base.actInv(objects[i])
        eye = base.inverse() * pin.SE3(cameras[i, :3, :3], cameras[i, :3, 3])
        mount = head.inverse() * eye
        if head_pose_convention is None:
            parent_error = np.linalg.norm(pin.log6(mount).vector)
            optical_error = np.linalg.norm(pin.log6(OPTICAL_MOUNT.inverse() * mount).vector)
            if parent_error < 1e-4:
                head_pose_convention = "parent_link"
            elif optical_error < 1e-4:
                head_pose_convention = "optical_mount"
            else:
                raise ValueError(f"unrecognized saved head pose at row {i}")
            reference_mount = mount * OPTICAL_MOUNT if head_pose_convention == "parent_link" else mount
        optical = mount * OPTICAL_MOUNT if head_pose_convention == "parent_link" else mount
        if np.linalg.norm(pin.log6(reference_mount.inverse() * optical).vector) > 1e-4:
            raise ValueError(f"non-rigid camera mount at row {i}")
        def off_axis(candidate_head):
            cam = candidate_head * reference_mount
            return angle(cam.rotation[:, 0], point - cam.translation)

        start = off_axis(head)
        goal = max(0., start - np.deg2rad(request_deg) * progress[i])
        row = dict(replay_row=int(i), sim_time_s=float(times[i]), authorized_release=(i in authorized), requested_deg=request_deg * progress[i], execution_frame=int(frames[i]), source_frame=int(source[i]), initial_deg=np.rad2deg(start))
        for mode in ("left_locked", "both_free", "both_rate_limited"):
            ids = np.array([k for k, n in enumerate(names) if "finger" not in n and
                            (mode != "left_locked" or not n.startswith("left_arm"))])
            q0 = nominal[ids]
            def eval_pose(x):
                q = nominal.copy()
                q[ids] = x
                l, r, cam_link = poses(q)
                errors = [pin.log6(old.inverse() * new).vector for old, new in ((left, l), (right, r))]
                return errors, off_axis(cam_link)
            def residual(x):
                wrists, gaze = eval_pose(x)
                return np.concatenate([*wrists, [max(0., gaze - goal)], 0.001 * (x - q0)])
            lo, hi = model.lowerPositionLimit[ids], model.upperPositionLimit[ids]
            seed = q0
            if mode == "both_rate_limited":
                if i == 0 or times[i] <= times[i-1]:
                    raise ValueError("release row needs a preceding control timestamp")
                seed = previous_solution if previous_row == i-1 else joints[i-1, ids]
                step = model.velocityLimit[ids] * (times[i] - times[i-1])
                lo, hi = np.maximum(lo, seed-step), np.minimum(hi, seed+step)
            x = least_squares(residual, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=100).x
            if mode == "both_rate_limited":
                previous_solution, previous_row = x, i
            wrists, gaze = eval_pose(x)
            mm = [float(1000 * np.linalg.norm(v[:3])) for v in wrists]
            deg = [float(np.rad2deg(np.linalg.norm(v[3:]))) for v in wrists]
            gap = float(np.rad2deg(max(0., gaze - goal)))
            row[mode] = dict(left_right_mm=mm, left_right_deg=deg, gaze_shortfall_deg=gap,
                             max_joint_delta_deg=float(np.max(np.rad2deg(np.abs(x-q0)))),
                             within_probe_tolerances=bool(max(mm)<=1 and max(deg)<=1 and gap<=0.2))
        row["both_rate_limited"]["q_rad"] = previous_solution.tolist()
        results.append(row)
    return dict(**identity, head_pose_convention=head_pose_convention,
                request_deg=request_deg, lead_seconds=lead_seconds,
                joint_order=[names[j] for j in ids], rows=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--degrees", type=float, default=10.0)
    parser.add_argument("--lead-seconds", type=float, default=0.0)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.episode, args.degrees, args.lead_seconds), indent=2, allow_nan=False)+"\n")
