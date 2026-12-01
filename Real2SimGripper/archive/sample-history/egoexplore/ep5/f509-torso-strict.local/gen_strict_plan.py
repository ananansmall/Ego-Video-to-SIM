"""Generate the post_on IK plan: smooth_wbc_track over F499-520 only.

Replicates the oven replayer's --plan-only setup exactly (the same scene,
targets, base reference), replaces solve_wbc_track with smooth_wbc_track
initialised from the frozen BASE plan, then blends the smoothed window back
into the original plan (the seams at F498/F521 stay original).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

REPO = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
sys.path.insert(0, str(REPO / 'examples/egoexplore/ep5/replay-oven-agile.high'))
sys.path.insert(0, str(REPO / 'examples/456483158-mobile-grasp/scene_agile'))
sys.path.insert(0, str(REPO / 'scripts'))

from replay_paired_scene import bp, lrt, rg, build_scene, torso_pitch_limits  # noqa: E402  (the oven copy)
from prepare_full_scene import sha256  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', type=Path, required=True)
    ap.add_argument('--base-plan', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--win', type=int, nargs=2, default=[499, 520])
    ap.add_argument('--sweeps', type=int, default=4)
    args = ap.parse_args()
    out = args.out
    (out).mkdir(parents=True, exist_ok=True)

    targets = np.load(args.pair / 'paired_targets.npz')
    meta = json.loads((args.pair / 'geometry.json').read_text())
    supports = meta['supports']
    torso_cap = np.radians(torso_pitch_limits(meta)[0] - torso_pitch_limits(meta)[1])
    mobile_release = meta.get('mobile_release')
    finish = meta.get('finish_456', mobile_release)
    scene_asset = Path(meta['full_scene'].get('scene_asset_dir')
                       or finish['scene_asset'])
    scene_meshes = scene_asset

    frames = targets['src_frames']
    target_T = targets['T_world_pad']
    reference = targets['T_world_object']
    pair_pad = targets['T_pad_object']
    retargeted = 'T_world_pad_retarget' in targets
    n = len(frames)
    fps = float(targets['video_fps'])

    scene, robot, material = build_scene(supports, planar_base=False, scene_meshes=scene_meshes)
    joints = robot.get_active_joints()
    joint_index = {j.get_name(): i for i, j in enumerate(joints)}
    planar = [joint_index[name] for name in ('planar_joint_x', 'planar_joint_y', 'planar_joint_yaw')
              if name in joint_index]
    native = [i for i in range(len(joints)) if i not in planar]
    arm = [joint_index[f'right_arm_joint{i+1}'] for i in range(6)]
    arm += [joint_index[f'torso_joint{i+1}'] for i in range(4)]
    left = [joint_index[f'left_arm_joint{i+1}'] for i in range(6)]
    q = robot.get_qpos()
    q[left] = rg.R1_LEFT_START
    lim = np.vstack((bp._limits('right'), [joints[i].get_limits()[0] for i in arm[6:]]))

    target_p, target_R = target_T[:, :3, 3], target_T[:, :3, :3]

    # the smoothing reference = the frozen plan's own base trajectory, so the
    # optimiser only removes jitter and never migrates the base family
    base_plan = np.load(args.base_plan)
    base_se2 = base_plan['base_se2']            # world base xy+yaw (planar+R1_BASE_P)
    q_plan = base_plan['arm_joint_targets']
    planar_xy = base_se2[:, :2].copy()
    yaw_abs = base_se2[:, 2]
    base_xy_ref = planar_xy.copy()
    ref_yaw_abs = yaw_abs.copy()

    baseline_pos = []
    baseline_ori = []
    for k in range(n):
        robot.set_root_pose(bp.se2_pose(*base_se2[k]))
        p_fk, R_fk = bp._gripper_pad_fk(robot, 'right', arm, q_plan[k])
        baseline_pos.append(np.linalg.norm(p_fk - target_p[k]) * 1000.)
        c = (np.trace(target_R[k].T @ R_fk) - 1.0) / 2.0
        baseline_ori.append(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
    print('frozen FK p95/ori p95', np.quantile(baseline_pos, .95),
          np.quantile(baseline_ori, .95), flush=True)

    x_init = np.zeros((n, 3 + len(arm)))
    x_init[:, 3:] = q_plan

    # smooth_wbc_track over the window: only the window frames are variable;
    # the seam frames (win-1, win+1) stay pinned by keeping their x_init rows
    # fixed through a large trust margin — implemented by optimising the window
    # slice with one frame of context on each side, then blending.
    w0, w1 = args.win
    i0 = int(np.searchsorted(frames, w0))       # first smoothed index
    i1 = int(np.searchsorted(frames, w1)) + 1   # one past the last
    ctx = 1                                     # one context frame each side
    s0, s1 = max(0, i0 - ctx), min(n, i1 + ctx)

    tgt = list(zip(target_p[s0:s1], target_R[s0:s1]))
    base_s, arm_s, pe_s, oe_s = lrt.smooth_wbc_track(
        robot, 'right', arm, lim,
        base_xy_ref[s0:s1, 0], base_xy_ref[s0:s1, 1], tgt, target_p[s0:s1],
        bp.se2_pose, bp._gripper_pad_fk, x_init[s0:s1],
        w_pos=42., w_ori=4., w_base=0.2, w_yaw=3., w_smooth=6.,
        base_range=0.001, yaw_max=0.001, use_yaw=True, sweeps=args.sweeps,
        ref_yaw=ref_yaw_abs[s0:s1])
    # convert the smoothed slice back to the world planar coords
    smooth_planar = base_s[:, :2]   # the smooth returns absolute planar xy
    smooth_yaw_abs = base_s[:, 2]
    smooth_arm = arm_s

    # Keep frozen seam frames and all outside frames bit-for-bit unchanged.
    blend = np.zeros(n)
    blend[i0:i1] = 1.
    new_base = base_se2.copy()
    new_q = q_plan.copy()
    for k in range(s0, s1):
        w = blend[k]
        # the smoothed slice minus its context rows maps to k
        j = k - s0
        sx = smooth_planar[j]
        syaw = smooth_yaw_abs[j]
        new_base[k, :2] = (1 - w) * base_se2[k, :2] + w * sx
        new_base[k, 2] = (1 - w) * base_se2[k, 2] + w * syaw
        candidate = (1 - w) * q_plan[k] + w * smooth_arm[j]
        if not np.all(np.abs(lrt.torso_link_pitch(q_plan[k, 6:9])) <= torso_cap + 1e-8):
            raise ValueError(f'Frozen torso target outside planning margin at frame {frames[k]}')
        lo, hi = 0., 1.
        for _ in range(24):
            alpha = (lo + hi) / 2
            trial = q_plan[k] + alpha * (candidate - q_plan[k])
            if np.all(np.abs(lrt.torso_link_pitch(trial[6:9])) <= torso_cap + 1e-8):
                lo = alpha
            else:
                hi = alpha
        new_q[k] = q_plan[k] + lo * (candidate - q_plan[k])

    seam_before = np.abs(np.diff(base_se2[max(0, i0 - 4):i0 + 2], axis=0)).max() * 1000
    seam_after = np.abs(np.diff(new_base[max(0, i0 - 4):i0 + 2], axis=0)).max() * 1000
    window_delta = np.abs(new_base[i0:i1] - base_se2[i0:i1]).max() * 1000
    outside_max = float(np.abs(np.delete(new_base - base_se2,
                                         np.s_[i0:i1], axis=0)).max() * 1000)
    print(json.dumps(dict(
        window=[int(frames[i0]), int(frames[min(n - 1, i1)])],
        seam_before_mm=round(float(seam_before), 1), seam_after_mm=round(float(seam_after), 1),
        window_max_plan_delta_mm=round(float(window_delta), 1),
        outside_plan_delta_mm=round(outside_max, 3),
        smooth_pos_err_p95_mm=round(float(np.quantile(pe_s, .95)), 1),
        smooth_ori_err_p95_deg=round(float(np.quantile(oe_s, .95)), 1)), indent=1), flush=True)

    np.savez_compressed(out / 'ik_plan.npz',
                        source_frames=frames,
                        package_sha256=base_plan['package_sha256'],
                        base_se2=new_base,
                        arm_joint_indices=base_plan['arm_joint_indices'],
                        arm_joint_targets=new_q,
                        position_error_mm=base_plan['position_error_mm'],
                        orientation_error_deg=base_plan['orientation_error_deg'],
                        smooth_window=[int(frames[i0]), int(frames[min(n - 1, i1)])],
                        smooth_seam_before_mm=round(float(seam_before), 2),
                        smooth_seam_after_mm=round(float(seam_after), 2))
    print('wrote', out / 'ik_plan.npz')


if __name__ == '__main__':
    main()
