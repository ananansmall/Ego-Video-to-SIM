"""Offline fixed-station release screen. Preserve both measured gripper poses."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

URDF = (Path(__file__).resolve().parents[4] /
        "third_party/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf")


def screen(episode, preserve_wrists=False, lead_seconds=0.):
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    tips = [model.getFrameId(name) for name in
            ("left_gripper_link", "right_gripper_link", "zed_link")]
    with h5py.File(episode) as h:
        rows = np.flatnonzero(h["events/authorized_release"][:])
        names = h["state/joint_names"].asstr()[:].tolist()
        joints = h["state/q_actual"][:, :][:, [names.index(n) for n in list(model.names)[1:]]]
        bases = h["state/base_world_se2"][:]
        objects = h["object/T_world_object"][:, :3, 3]
        intrinsic = h["vision/K_head"][:]
        size = h["vision/head_size_wh"][:]
        frames = h["timeline/execution_frame"][:]
        times = h["timeline/sim_time_s"][:]
        measured_head = h["vision/T_world_head_sapien"][:]
    if not len(rows):
        raise ValueError("no authorized release rows")
    if not np.isfinite(lead_seconds) or lead_seconds < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("expected a nonnegative lead and increasing simulation time")
    release = set(rows.tolist())
    progress = {int(i): 1. for i in rows}
    if lead_seconds:
        for start in rows[np.r_[True, np.diff(rows) != 1]]:
            for i in np.flatnonzero((times >= times[start] - lead_seconds) & (times < times[start])):
                progress[i] = max(progress.get(i, 0.), 1 - (times[start] - times[i]) / lead_seconds)
        rows = np.array(sorted(progress))
    variables = [i for i, n in enumerate(list(model.names)[1:]) if "finger" not in n]
    low, high = model.lowerPositionLimit[variables], model.upperPositionLimit[variables]
    correction = np.zeros(len(variables))
    results = []
    for index, row in enumerate(rows):
        if index and row != rows[index-1] + 1:
            correction.fill(0.)
        nominal = joints[row].copy()
        xy = bases[row, :2]
        yaw = bases[row, 2]
        point = Rotation.from_euler("z", -yaw).apply(objects[row] - np.r_[xy, 0.0])

        def poses(x):
            q = nominal.copy()
            q[variables] = x
            pin.framesForwardKinematics(model, data, q)
            return [data.oMf[f].copy() for f in tips]

        x0 = nominal[variables]
        references = poses(x0)
        dt = float(times[row] - times[row-1]) if row else None
        if lead_seconds and dt is None:
            raise ValueError("continuous window has no preceding measured state")
        entry = joints[max(0, row-1), variables]
        if index and row == rows[index-1] + 1:
            entry = previous_solution
        lo, hi = low, high
        if lead_seconds:
            step = model.velocityLimit[variables] * dt
            lo, hi = np.maximum(low, entry-step), np.minimum(high, entry+step)

        def image(head):
            ray = head.actInv(point)
            uv = (intrinsic @ ray)[:2] / max(ray[2], 1e-6)
            return uv, ray[2]

        def residual(x):
            *hands, head = poses(x)
            uv, depth = image(head)
            # Position in metres and rotation in radians; 1 pixel interior guard.
            screen_error = (np.minimum(uv - image_low, 0) + np.maximum(uv - image_high, 0))
            wrists = [pin.log6(ref.inverse() * hand).vector for ref, hand in zip(references, hands)]
            return np.concatenate([*wrists, screen_error / intrinsic[[0, 1], [0, 1]],
                         [min(depth - 0.001, 0.0)], 0.001 * (x - x0)])

        uv0, z0 = image(references[-1])
        remaining = 1. - progress[row]
        image_low = 1 + remaining * np.minimum(uv0 - 1, 0.)
        image_high = size - 2 + remaining * np.maximum(uv0 - (size - 2), 0.)
        # SAPIEN camera coordinates are forward, left, up.
        measured = measured_head[row]
        ray = measured[:3, :3].T @ (objects[row] - measured[:3, 3])
        optical_ray = np.array([-ray[1], -ray[2], ray[0]])
        uv_recorded = (intrinsic @ optical_ray)[:2] / max(optical_ray[2], 1e-6)
        if not np.allclose(uv0, uv_recorded, atol=0.05, rtol=0):
            raise ValueError(f"frame {frames[row]}: FK projection disagrees with recorded head camera")
        x = least_squares(residual, np.clip(x0 + correction, lo, hi), bounds=(lo, hi),
                          max_nfev=100).x
        if preserve_wrists:
            # Project the visible candidate back onto both measured wrist poses.
            visible_seed = x.copy()

            def wrist_residual(state):
                hands = poses(state)[:2]
                errors = [pin.log6(ref.inverse() * hand).vector for ref, hand in zip(references, hands)]
                return np.concatenate([*errors, 0.001 * (state - visible_seed)])

            x = least_squares(wrist_residual, visible_seed, bounds=(lo, hi), max_nfev=100).x
        minimum_move_s = float(np.max(np.abs(x - entry) / model.velocityLimit[variables])) if row else None
        previous_solution = x.copy()
        correction = x - x0
        *hands, head = poses(x)
        uv, depth = image(head)
        pos = [float(np.linalg.norm(a.translation - b.translation) * 1000)
               for a, b in zip(references, hands)]
        rot = [float(np.rad2deg(np.linalg.norm(pin.log3(a.rotation.T @ b.rotation))))
               for a, b in zip(references, hands)]
        changes = {model.names[i + 1]: float(np.rad2deg(delta)) for i, delta in zip(variables, correction)}
        results.append(dict(row=int(row), authorized=row in release, frame=int(frames[row]), baseline_visible=bool(z0 > 0 and
                            np.all((uv0 >= 0) & (uv0 < size))), candidate_visible=bool(depth > 0 and
                            np.all((uv >= 0) & (uv < size))), uv=uv.tolist(), minimum_move_s=minimum_move_s, available_s=dt, joint_delta_deg=changes, wrist_mm=pos,
                            wrist_deg=rot, max_change_deg=float(np.rad2deg(np.max(np.abs(correction))))))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preserve-wrists", action="store_true")
    parser.add_argument("--lead-seconds", type=float, default=0.)
    args = parser.parse_args()
    args.output.write_text(json.dumps(screen(args.episode, args.preserve_wrists, args.lead_seconds), indent=2, allow_nan=False) + "\n")
