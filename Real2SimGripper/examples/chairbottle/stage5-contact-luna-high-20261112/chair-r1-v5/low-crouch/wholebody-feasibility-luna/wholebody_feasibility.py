"""Framewise WBC feasibility check for torso-safe Chairbottle poses."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
LOW = ROOT / "examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch"
SOURCE = ROOT / "examples/456483158-mobile-grasp/scene_agile/replay_paired_scene.py"
PACKAGE = LOW / "drive-ab-20261112/A-placement-grasp/package"
PLAN = LOW / "drive-ab-20261112/A-placement-grasp/ik/ik_plan.npz"
TRACE = LOW / "drive-ab-20261112/A-placement-grasp/verified-shared-replay/exec_trace.npz"
OUT = LOW / "wholebody-feasibility-luna"


def main():
    sys.path.insert(0, str(SOURCE.parent))
    from replay_paired_scene import _build_scene, bp, lrt

    with np.load(TRACE, allow_pickle=False) as data:
        frames = data["source_frames"].astype(int)
        base = data["base_se2"].astype(float)
        arm_idx = data["arm_joint_indices"].astype(int)
        actual_q = data["q_actual"][:, arm_idx].astype(float)
        target_pad = data["actual_pad"].astype(float)
    with np.load(PLAN, allow_pickle=False) as plan:
        planned_torso = plan["arm_joint_targets"][:, 6:9].astype(float)

    scene, robot = _build_scene(planar_base=False)
    joints = robot.get_active_joints()
    lim = np.vstack((bp._limits("right"), [joints[i].get_limits()[0] for i in arm_idx[6:]]))
    pitch_caps = np.radians(np.array([35., 45., 18.]) - [1., 1., 1.])
    windows = [(217, 226), (541, 566)]
    results = []
    all_solution_base = base.copy()
    all_solution_arm = actual_q.copy()
    for first, last in windows:
        indices = np.flatnonzero((frames >= first) & (frames <= last))
        prev = indices[0] - 1
        ref = base[indices]
        yaw = np.unwrap(ref[:, 2])
        prev_yaw = np.unwrap(base[max(0, prev):indices[0]+1, 2])[-2]
        initial = np.r_[base[prev, :2] - ref[0, :2], prev_yaw - yaw[0], actual_q[prev]]
        result_base, result_arm, pe, oe = lrt.solve_wbc_track(
            robot, "right", arm_idx, lim,
            ref[:, 0], ref[:, 1],
            [(target_pad[k, :3, 3], target_pad[k, :3, :3]) for k in indices],
            target_pad[indices, :3, 3], bp.se2_pose, bp._gripper_pad_fk,
            w_pos=50., w_ori=20., w_base=2., w_yaw=2., base_range=.02,
            yaw_max=np.radians(2.), n_local=0, n_rand=0,
            base_step_max=.025, joint_step_max=10., w_cont=.3, w_bcont=1.,
            max_nfev=80, diff_step=1e-4, ref_yaw=yaw,
            q_neutral=actual_q[indices].mean(axis=0), torso_pitch=pitch_caps,
            initial_state=initial, optimize_continuity=True)
        absolute = np.abs(np.degrees(lrt.torso_link_pitch(result_arm[:, 6:9])))
        all_solution_base[indices] = result_base
        all_solution_arm[indices] = result_arm
        base_delta = result_base[:, :2] - ref[:, :2]
        yaw_delta = np.degrees(np.unwrap(result_base[:, 2] - yaw))
        step_xy = np.linalg.norm(np.diff(result_base[:, :2], axis=0), axis=1)
        results.append(dict(
            frame_range=[first, last],
            max_position_error_mm=float(pe.max()),
            max_orientation_error_deg=float(oe.max()),
            max_base_offset_mm=float(np.linalg.norm(base_delta, axis=1).max() * 1000),
            max_yaw_offset_deg=float(np.abs(yaw_delta).max()),
            max_base_step_mm=float(step_xy.max()) if len(step_xy) else 0.,
            max_abs_torso_pitch_deg=absolute.max(axis=0).tolist(),
            max_joint_limit_violation_deg=float(np.maximum(np.maximum(lim[:, 0]-result_arm, result_arm-lim[:, 1]), 0).max() * 180/np.pi),
            within_pose_gate=bool(pe.max() <= 3. and oe.max() <= 1.),
            within_local_base_bounds=bool(np.linalg.norm(base_delta, axis=1).max() <= .020001 and np.abs(yaw_delta).max() <= 2.001),
            continuous_base=bool((step_xy <= .025001).all()),
        ))
    report = dict(
        method="solve_wbc_track per contiguous violation window; joint base x/y/yaw and arm/torso; measured baseline actual_pad SE3 targets; torso absolute pitch caps [34,44,17] deg; base offset +/-20mm, yaw +/-2deg; 25mm maximum XY step",
        frozen_package_sha256="ce8f8d365fcbaaea2ddeb56acadbcc774ca024ee8849385e3e886cf5ff1b51b5",
        windows=results,
        all_windows_feasible=all(x["within_pose_gate"] and x["within_local_base_bounds"] and x["continuous_base"] for x in results),
        note="Framewise kinematic feasibility only; no physics replay run by this script.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "feasibility.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(OUT / "feasible_windows.npz", source_frames=frames,
                        base_se2=all_solution_base, arm_joint_targets=all_solution_arm)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
