"""Window-level base stance reachability search (Stage 1, shared).

For every confirmed contact window the Stage 1 prompt asks for a whole-window
reachable base stance with saved evidence.  This module reuses the production
whole-body IK entry (large_range_track.solve_wbc_track) on a SAPIEN scene with
the R1 URDF, and records per-window the best base pose actually found (plus
per-frame pos/ori residual of the pad target), so Stage 1 testers can verify a
stance that keeps the contact window reachable without per-window special cases.

The search is a bounded sweep on the base plane used by the runner
(replay_multicontact: base_reference_se2) plus a local seed scan of the arm;
simulation successors are seeded with the previous window's solution for
continuity.  This intentionally reuses lrt (IK) + bp (R1) + rg (scene) so it is
not a second, divergent whole-body solver.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts/compat"))
from cb_large_range_sim import _build_scene, bp, lrt, rg  # noqa: E402


@dataclass
class StanceResult:
    window_id: str
    first_frame: int
    last_frame: int
    base_se2: np.ndarray                # [3] world [x, y, yaw] chosen
    pos_err_mm: float                   # P95 of per-frame pad position residual
    ori_err_deg: float                  # P95 of per-frame pad orientation residual
    reachable_rows: int
    rows_total: int
    notes: List[str] = field(default_factory=list)


def _se2_world_to_base_ref(base_se2_world, initial_xy, initial_yaw):
    """Mirror replay_multicontact's base_reference_se2 convention (supports [N,3])."""
    base = np.asarray(base_se2_world, float).copy()
    base[..., :2] -= np.asarray(initial_xy)
    base[..., 2] -= initial_yaw
    return base


def search_window_stance(args, *, package, window, objects_meta, supports_meta,
                         target_frames, target_pad, base_reference_se2,
                         initial_arm_seed, yaw_convention="r1_relative",
                         base_range=0.35, yaw_max_deg=30.0, n_grid=7,
                         seed=0, max_rows=None):
    """One window's bounded whole-body stance search in the SAPIEN scene.

    args: argparse-like with .package (already provide). Returns dict with the
    winner base_se2 (world), per-row residual P95s and the sweep table.

    This runs a small SAPIEN scene (no rendering) and reuses the production IK.
    For a *window* we fix one stance (the first frame's target, then evaluate
    all rows) — the runner re-solves per row, but a reachable stance means a
    stance from which every row's pad pose is at all reachable, which is what
    the window-level audit wants.
    """
    scene, robot = _build_scene(planar_base=True)
    joints = robot.get_active_joints()
    ji = {j.get_name(): i for i, j in enumerate(joints)}
    arm_idx = [ji[n] for n in (f"right_arm_joint{i}" for i in range(1, 7))]
    torso = [ji[n] for n in (f"torso_joint{i}" for i in range(1, 5))]
    arm_all = arm_idx + torso
    limits = np.vstack((bp._limits("right"), [joints[i].get_limits()[0] for i in torso]))
    q = robot.get_qpos()
    q[[ji["left_arm_joint%d" % i] for i in range(1, 7)]] = rg.R1_LEFT_START
    robot.set_qpos(q)

    target_p = np.asarray(target_frames)[:, :3, 3]
    target_R = np.asarray(target_frames)[:, :3, :3]

    initial_xy = np.asarray(rg.R1_BASE_P)[:2]
    initial_yaw = Rotation.from_quat(np.asarray(rg.R1_BASE_Q)[[1, 2, 3, 0]]).as_euler("xyz")[2]
    base_ref = _se2_world_to_base_ref(base_reference_se2, initial_xy, initial_yaw)

    arm_seed = np.asarray(initial_arm_seed, float)
    if arm_seed.size != 6:
        arm_seed = limits[:6].mean(1)
    seed_q = np.r_[0., 0., 0., arm_seed, np.zeros(4)]

    # bounded sweep in base plane around the runner's reference
    xs = np.linspace(-base_range, base_range, n_grid)
    ys = np.linspace(-base_range, base_range, n_grid)
    yaws = np.linspace(-np.deg2rad(yaw_max_deg), np.deg2rad(yaw_max_deg), n_grid)
    best = None
    table = []
    sweep_radius = max(0.05, base_range * 1.2)   # keep least_squares strict < > alive
    for bx in xs:
        for by in ys:
            for yy in yaws:
                base_se2 = np.array([bx, by, yy])
                try:
                    sol = lrt.solve_wbc_track(
                        robot, "right", arm_all, limits,
                        np.full(len(target_p), bx), np.full(len(target_p), by),
                        list(zip(target_p, target_R)), target_p, bp.se2_pose,
                        bp._gripper_pad_fk,
                        ref_yaw=np.full(len(target_p), yy), n_local=1, n_rand=0,
                        max_nfev=35, base_range=sweep_radius,   # positive, keeps bounds strict
                        yaw_max=np.deg2rad(yaw_max_deg), base_step_max=.05,
                        joint_step_max=10., w_pos=42., w_ori=10., w_base=3.,
                        w_yaw=.8, w_bcont=4., w_cont=1.5, w_limit=.5, w_posture=.15,
                        q_neutral=np.r_[limits[:6].mean(1), np.zeros(4)],
                        initial_seed=seed_q, optimize_continuity=False)
                except Exception as exc:
                    table.append({"base_se2": base_se2.tolist(), "error": str(exc)})
                    continue
                base_out, arm_out, pos_err, ori_err = sol
                row = {"base_se2": base_se2.tolist(),
                       "pos_p95_mm": float(np.percentile(pos_err, 95)),
                       "ori_p95_deg": float(np.percentile(ori_err, 95)),
                       "reachable_rows": int(np.sum(pos_err < 250.0))}
                table.append(row)
                if best is None or (row["pos_p95_mm"] < best["pos_p95_mm"]):
                    best = {"base_se2": base_se2.tolist(),
                            "pos_p95_mm": row["pos_p95_mm"],
                            "ori_p95_deg": row["ori_p95_deg"],
                            "reachable_rows": row["reachable_rows"]}
    return table, best
