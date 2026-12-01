"""Find jaw contact openings against the MuJoCo bottle collision hull at fixed pad pose."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from file015_mujoco_r1_fk_probe import BASE, JOINTS, load_commands


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("geometry", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--penetration-tolerance-mm", type=float, default=.1)
    a = p.parse_args()
    threshold = -a.penetration_tolerance_mm/1000
    model = mujoco.MjModel.from_xml_path(str(a.model))
    data = mujoco.MjData(model)
    fingers = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"right_gripper_finger_link{i}") for i in (1,2)]
    bottle_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "file015_reference_vial")
    if min(fingers+[bottle_body]) < 0:
        raise ValueError("Missing finger or bottle collision link")
    geoms = [np.flatnonzero(model.geom_bodyid == b).item() for b in fingers + [bottle_body]]
    mocap = model.body_mocapid[bottle_body]
    joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in BASE+JOINTS]
    addr = model.jnt_qposadr[joints]
    commands = load_commands(a.trace, a.csv)
    with np.load(a.geometry, allow_pickle=False) as g:
        data_npz = dict(g)
    if not np.array_equal(data_npz["source_frames"], [row[0] for row in commands]):
        raise ValueError("Geometry and IK commands are on different source frames")
    results = []
    for (frame, base, commands), T in zip(commands, data_npz["world_object"], strict=True):
        data.qpos[addr] = np.r_[base, commands]
        data.mocap_pos[mocap] = T[:3,3]
        mujoco.mju_mat2Quat(data.mocap_quat[mocap], T[:3,:3].copy().reshape(-1))
        grips = []
        gaps = []
        for geom, joint, qaddr in zip(geoms[:2], joints[-2:], addr[-2:]):
            def gap(q):
                data.qpos[qaddr] = q
                mujoco.mj_forward(model, data)
                return float(mujoco.mj_geomDistance(model, data, geom, geoms[2], .2, None))

            gaps.append(gap(float(data.qpos[qaddr])) * 1000)
            lo, hi = model.jnt_range[joint].copy()
            if not gap(lo) <= threshold < gap(hi):
                raise ValueError(f"F{frame}: cannot find a contact transition within jaw travel")
            for _ in range(32):
                mid = (lo + hi) / 2
                if gap(mid) > threshold:
                    hi = mid
                else:
                    lo = mid
            grips.append(float(hi))
        results.append(dict(source_frame=frame, original_gap_mm=gaps, hull_calibrated_grip_m=grips))
    guesses = np.array([r["hull_calibrated_grip_m"] for r in results])
    spread = float(np.max(np.ptp(guesses, axis=0)))
    report = dict(frames=results, calibration_spread_mm=1000*spread, penetration_tolerance_mm=a.penetration_tolerance_mm,
                  tested_geometry="MuJoCo convex hull vs actual finger boxes, fixed reference pose")
    a.out.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    if spread > .0005:
        raise ValueError("The fixed object-frame grasp yields inconsistent per-jaw contact openings")
    data_npz["grip"] = np.broadcast_to(np.median(guesses, axis=0), data_npz["grip"].shape)
    np.savez_compressed(a.out.with_suffix(".npz"), **data_npz)


if __name__ == "__main__":
    main()
