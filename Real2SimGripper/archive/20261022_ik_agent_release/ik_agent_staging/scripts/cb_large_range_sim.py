#!/usr/bin/env python3
"""cb_large_range_sim.py — chairbottle 右手大范围移动 → 完整 R1 物理仿真渲染 (A 方案)。

任务脚本 (thin): 只负责加载本任务的目标位姿序列并驱动渲染。
通用逻辑 (底盘跟随 / 限位感知 IK / 相机) 全部在 large_range_track.py;
场景/物理/相机原语复用主管线 robotwin_r1_duck_grasp.py (完整 R1 + 地面 + PD)。

重定向: chairbottle 无 dex_retargeting 依赖; 用 SVD (cb_svd_retarget.py) 从 MANO 三点
(wrist/拇指尖/食指尖) 解世界系夹爪位姿。底盘偏置/手高对齐由 large_range_track.comfort_frame
从机器人工作空间自动推导, 无按任务硬编码。
"""
import os
import sys
import json
import time
import argparse
import numpy as np

import sapien.core as sapien
import imageio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robotwin_r1_duck_grasp as rg      # noqa: E402  主管线: 场景/物理/相机原语
import bp14_dual_arm_sim as bp            # noqa: E402  原语: fk_pad / resolve / se2_pose / _limits
import large_range_track as lrt           # noqa: E402  通用内核 (泛化层)

CB_TARGETS = "/cto_studio/linzhengan/3d_ws/_scratch/chairbottle/cb_right_targets.npz"
CB_HAWOR = "/cto_studio/linzhengan/mano_ws/output/mano/chairbottle/hawor/reconstruction/hawor_results_0_592.npz"
OUT_GIF = os.path.join(rg.OUT_DIR, "chairbottle_large_range.gif")
RESULTS_DIR = os.path.join(os.path.dirname(HERE), "results")
BASE_SMOOTH_WIN = 9               # 底盘水平轨迹平滑窗口 (0=不平滑)
EGO_BACK, EGO_UP = 0.30, 0.20     # 第一视角: 沿光轴后拉 / 竖直抬高 (看清世界, 视线方向不变)


def _build_scene():
    """完整 R1 + 地面 + 远墙 (无静止桌子: 大范围移动任务)。"""
    engine = sapien.Engine()
    scene = rg.setup_scene(engine)
    rg.create_box(scene, sapien.Pose(p=[0, -5.0, 1.5]), half_size=[8, 0.3, 1.5],
                  color=(1, 0.9, 0.9), name="wall", is_static=True)
    tmp_urdf = "/tmp/r1_lr_abs.urdf"
    rg.make_r1_urdf_abs(bp.R1_URDF, tmp_urdf)
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    robot = loader.load(tmp_urdf)
    robot.set_root_pose(sapien.Pose(p=rg.R1_BASE_P, q=rg.R1_BASE_Q))
    return scene, robot


def _dump_metrics(payload):
    """把本轮指标+配置落盘到 results/chairbottle_large_range.json, 供后续改动对比。

    此前指标只在终端打印、不留档 -> 每次改动无法直接对比, 只能重跑。"""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "chairbottle_large_range.json")
    with open(path, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1, default=float)
    print(f"  指标 -> {path}")
    return path


def _plot_follow(path, tgt_p, ik_p, phys_p, base_xy, pos_err, ori_err,
                 phys_err, phys_ori, transit):
    """轨迹 vs 跟随 对比图: 3D 路径 / 俯视路径 / 逐帧位置误差 / 姿态+底盘速度。

    目的: 一眼看清「目标怎么走、IK 解怎么跟、物理执行又落后多少」,
    以及误差集中在哪些帧 (灰底 = 分支过渡窗口)。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    N = len(tgt_p)
    f = np.arange(N)
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.22)

    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax.plot(tgt_p[:, 0], tgt_p[:, 1], tgt_p[:, 2], "-", lw=2.4, c="tab:blue", label="target (hand)")
    ax.plot(ik_p[:, 0], ik_p[:, 1], ik_p[:, 2], "-", lw=1.4, c="tab:orange", label="IK solution")
    ax.plot(phys_p[:, 0], phys_p[:, 1], phys_p[:, 2], "-", lw=1.2, c="tab:green", label="physics follow")
    ax.plot(base_xy[:, 0], base_xy[:, 1], np.zeros(N), "-", lw=1.0, c="0.6", label="base path")
    ax.scatter(tgt_p[0, 0], tgt_p[0, 1], tgt_p[0, 2], c="k", s=30, marker="o")
    ax.scatter(tgt_p[-1, 0], tgt_p[-1, 1], tgt_p[-1, 2], c="k", s=30, marker="X")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title("3D end-effector trajectory")
    ax.legend(loc="upper left", fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(tgt_p[:, 0], tgt_p[:, 1], "-", lw=2.4, c="tab:blue", label="target")
    ax.plot(ik_p[:, 0], ik_p[:, 1], "-", lw=1.4, c="tab:orange", label="IK")
    ax.plot(phys_p[:, 0], phys_p[:, 1], "-", lw=1.2, c="tab:green", label="physics")
    ax.plot(base_xy[:, 0], base_xy[:, 1], "--", lw=1.0, c="0.6", label="base")
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Top view (x-y)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 0])
    for i in np.where(transit)[0]:
        ax.axvspan(i - 0.5, i + 0.5, color="0.85", lw=0)
    ax.plot(f, pos_err, lw=1.3, c="tab:orange", label=f"IK  mean {pos_err.mean():.1f}mm")
    ax.plot(f, phys_err, lw=1.3, c="tab:green", label=f"physics mean {phys_err.mean():.1f}mm")
    ax.set_xlabel("frame"); ax.set_ylabel("position error [mm]")
    ax.set_title("Per-frame position error (grey = branch transition)")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(f, ori_err, lw=1.2, c="tab:orange", label=f"IK ori {ori_err.mean():.2f}deg")
    ax.plot(f, phys_ori, lw=1.2, c="tab:green", label=f"physics ori {phys_ori.mean():.2f}deg")
    ax.set_xlabel("frame"); ax.set_ylabel("orientation error [deg]")
    ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=9)
    ax2 = ax.twinx()
    bstep = np.r_[0.0, np.linalg.norm(np.diff(base_xy, axis=0), axis=1)] * 1000
    ax2.plot(f, bstep, lw=1.0, c="0.5", alpha=0.8, label="base step [mm/frame]")
    ax2.set_ylabel("base step [mm/frame]", color="0.4")
    ax2.legend(loc="upper right", fontsize=8)
    ax.set_title("Orientation error & base speed")

    fig.suptitle(f"chairbottle large-range: trajectory tracking ({N} frames)", fontsize=13)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  轨迹跟随对比图 -> {path}")
    return path


def main(stride=1, ik_only=False, base_smooth=None, wbc=True,
         w_base=None, base_range=None, use_yaw=True, smooth=False, w_smooth=2.0,
         post_win=11, post_base_step=None, post_arm_step=None, re_resolve=False,
         w_cont=3.0, w_bcont=None, posture_weight=0.0, joint_step_max=180.0,
         base_step_max=0.05, spread_max=25.0, arm_beam=0,
         limit_weight=1.0, limit_margin=20.0, phys_only=False, phys_steps=40,
         stiff_scale=1.0, n_local=2, n_rand=1, max_nfev=150):
    base_smooth = BASE_SMOOTH_WIN if base_smooth is None else base_smooth
    # ---- WBC 参数: 默认 auto (稳健全局基准, 所有轨迹共用), 显式传入则覆盖 ----
    _manual = any(v is not None for v in (w_base, w_bcont, base_range))
    autop = lrt.auto_wbc_params(w_base=w_base, w_bcont=w_bcont, base_range=base_range)
    w_base, w_bcont, base_range = autop["w_base"], autop["w_bcont"], autop["base_range"]
    print(f"  WBC 参数 ({'显式覆盖' if _manual else 'auto 稳健基准'}): "
          f"w_base={w_base} w_bcont={w_bcont} base_range={base_range}")
    d = np.load(CB_TARGETS)
    pos0, rot0, grip0 = d["pos"], d["rot"], d["grip"]
    Nfull = len(pos0)
    # 目标位姿清洗: 修复上游重定向/SVD 产生的离群跳变帧 (如 ~180° 姿态翻转),
    # 否则 IK 会忠实跟踪跳变 -> 机械臂分支翻转 -> 视觉上"不平滑"。根因修复。
    pos0, rot0, bad = lrt.clean_pose_sequence(pos0, rot0)
    print(f"chairbottle 右手大范围移动: 原始 {Nfull} 帧 (stride={stride}); "
          f"目标清洗修复离群帧 {len(bad)} 个 {bad[:10]}{'...' if len(bad) > 10 else ''}")

    scene, robot = _build_scene()
    joints = robot.get_active_joints()
    jmap = {j.get_name(): j for j in joints}
    nm2i = {j.get_name(): k for k, j in enumerate(joints)}
    Rsel = [nm2i[f"right_arm_joint{i+1}"] for i in range(6)]
    limR = bp._limits("right")
    side = "right"

    # ---- 泛化: 从机器人工作空间自动推导底盘偏置 + 手高对齐中心 ----
    cf = lrt.comfort_frame(robot, side, Rsel, limR, bp._gripper_pad_fk)
    print(f"  舒适帧(自动): base_off={np.round(cf['base_off'],3)}  z_center={cf['z_center']:.3f}  "
          f"ws_z=({cf['ws_z'][0]:.2f},{cf['ws_z'][1]:.2f})")

    # 高度对齐 + 底盘跟随 均在**全分辨率**下完成, 之后再下采样
    # (否则先下采样再平滑会把底盘轨迹抹平, 导致手臂够不到)
    pos_f, z_shift = lrt.fit_height(pos0, cf["z_center"], cf["ws_z"])
    # 数据集真实 ego 相机 (SLAM 世界系, OpenCV 约定 z=前/y=下); 与手部同步做高度对齐平移,
    # 保持"相机-手"相对关系 -> 第一视角即人手在真实世界看到的画面。
    # 优先用 targets 里**已做 SLAM 段对齐**的相机外参 (与手部同一连续世界系); 无则回退原文件。
    if "R_c2w" in d.files and "t_c2w" in d.files:
        R_c2w, t_c2w = d["R_c2w"].copy(), d["t_c2w"].copy()
    else:
        _hz = np.load(CB_HAWOR)
        R_c2w, t_c2w = _hz["R_c2w"].copy(), _hz["t_c2w"].copy()
    t_c2w[:, 2] += z_shift
    base_ref = np.asarray(rg.R1_BASE_P, np.float64)[:2]
    base_full, _, _ = lrt.track_base(pos_f[:, :2], cf["base_off"], base_ref,
                                     smooth_win=base_smooth, smooth_fn=rg.smooth_traj)

    idx = np.arange(0, Nfull, stride)
    pos, rot, grip = pos_f[idx], rot0[idx], grip0[idx]
    R_c2w, t_c2w = R_c2w[idx], t_c2w[idx]
    base_xy = base_full[idx]
    N = len(idx)
    dx = base_xy[:, 0] - base_ref[0]
    dy = base_xy[:, 1] - base_ref[1]
    byaw = np.zeros(N)
    print(f"  → 采样后 {N} 帧")
    print(f"  手高对齐: 平移 {z_shift:+.3f}m -> 手高 {pos[:,2].min():.2f}~{pos[:,2].max():.2f}m")
    for a, nm in enumerate("xyz"):
        print(f"  世界目标 {nm}: {pos[:,a].min():.2f}~{pos[:,a].max():.2f} m (幅度 {np.ptp(pos[:,a]):.2f})")
    step = np.linalg.norm(np.diff(base_xy, axis=0), axis=1)
    print(f"  底盘轨迹: x {dx.min():.2f}~{dx.max():.2f}  y {dy.min():.2f}~{dy.max():.2f} m "
          f"(行程 {step.sum():.2f} m, 平滑窗 {base_smooth})")
    print(f"  底盘步长 max {step.max()*1000:.1f}mm/帧  p95 {np.percentile(step,95)*1000:.1f}mm")
    dx0, dy0 = dx.copy(), dy.copy()          # 启发式跟随参考 (WBC 的正则中心)

    # 世界系 pad 目标
    robot.set_root_pose(sapien.Pose(p=rg.R1_BASE_P, q=rg.R1_BASE_Q))
    pad_p = pos + np.einsum("nij,j->ni", rot, np.array([rg.PAD_FWD, 0.0, 0.0]))
    tgt = [(pad_p[k], rot[k]) for k in range(N)]

    # ---- 求解: 全身 IK (WBC, 底盘+臂联合) 或 解耦 (旧方案) ----
    _t_solve = time.time()
    if wbc:
        print("  全身 IK (WBC: 底盘 x,y,yaw + 臂 联合求解)...")
        base_xyz, arm, pos_err, ori_err = lrt.solve_wbc_track(
            robot, side, Rsel, limR, dx, dy, tgt, pad_p, bp.se2_pose, bp._gripper_pad_fk,
            w_base=w_base, base_range=base_range, use_yaw=use_yaw,
            w_cont=w_cont, w_bcont=w_bcont,
            w_posture=posture_weight, joint_step_max=joint_step_max,
            base_step_max=base_step_max,
            w_limit=limit_weight, limit_margin_deg=limit_margin,
            n_local=n_local, n_rand=n_rand, max_nfev=max_nfev)
        dx, dy, byaw = base_xyz[:, 0], base_xyz[:, 1], base_xyz[:, 2]
        base_xy = base_ref + np.stack([dx, dy], axis=1)
        step0 = np.linalg.norm(np.diff(base_xy, axis=0), axis=1)
        j0 = bp.traj_metrics(arm)[1]
        print(f"  [WBC 逐帧] 底盘步长 max {step0.max()*1000:.0f}mm p95 {np.percentile(step0,95)*1000:.0f}mm "
              f"| 臂 jerk {j0:.2f} | 位置 mean {pos_err.mean():.1f}mm | 姿态 mean {ori_err.mean():.2f}deg")
        if smooth:
            print("  时序优化 (离线 MPC: 跟踪 + Laplacian 平滑)...")
            x_init = np.concatenate([base_xyz[:, :2] - np.stack([dx0, dy0], axis=1),
                                     base_xyz[:, 2:3], arm], axis=1)
            base_xyz, arm, pos_err, ori_err = lrt.smooth_wbc_track(
                robot, side, Rsel, limR, dx0, dy0, tgt, pad_p,
                bp.se2_pose, bp._gripper_pad_fk, x_init,
                w_base=w_base, w_smooth=w_smooth, base_range=base_range, use_yaw=use_yaw)
            dx, dy, byaw = base_xyz[:, 0], base_xyz[:, 1], base_xyz[:, 2]
            base_xy = base_ref + np.stack([dx, dy], axis=1)
            step1 = np.linalg.norm(np.diff(base_xy, axis=0), axis=1)
            j1 = bp.traj_metrics(arm)[1]
            print(f"  [时序平滑] 底盘步长 max {step1.max()*1000:.0f}mm p95 {np.percentile(step1,95)*1000:.0f}mm "
                  f"| 臂 jerk {j1:.2f} | 位置 mean {pos_err.mean():.1f}mm | 姿态 mean {ori_err.mean():.2f}deg")
        print(f"  WBC 底盘修正: 相对跟随参考 偏移 max "
              f"x {np.abs(dx - dx0).max()*1000:.0f}mm y {np.abs(dy - dy0).max()*1000:.0f}mm "
              f"| yaw {np.degrees(np.abs(byaw)).max():.1f}deg")
        # 诊断: 尾段(位置误差最大段) 底盘解 vs 参考, 判断是否被 base_range 卡住
        _w = int(np.argsort(pos_err)[::-1][0])
        print(f"  诊断 误差最大帧 idx={_w}: 底盘参考(dx0,dy0)=({dx0[_w]*1000:.0f},{dy0[_w]*1000:.0f})mm "
              f"WBC解=({base_xyz[_w,0]*1000:.0f},{base_xyz[_w,1]*1000:.0f})mm "
              f"偏移=({(base_xyz[_w,0]-dx0[_w])*1000:.0f},{(base_xyz[_w,1]-dy0[_w])*1000:.0f})mm "
              f"base_range={base_range}m")
        print(f"  诊断 该帧臂关节解={np.round(np.degrees(arm[_w]),1).tolist()}deg "
              f"限位={np.round(np.degrees(limR),1).tolist()}")
        # 定位跳变帧: 区分是底盘跳还是臂分支跳, 便于针对性处理
        _dq = np.degrees(np.abs(np.diff(arm, axis=0))).max(axis=1)
        _db = np.linalg.norm(np.diff(base_xyz[:, :2], axis=0), axis=1) * 1000
        _jump = np.where((_dq > 60) | (_db > 60))[0] + 1
        print(f"  诊断 跳变帧 (臂>60° 或 底盘>60mm): {_jump.tolist()}")
        _bad = np.where(pos_err > 100)[0]
        print(f"  诊断 位置误差>100mm 帧数 {len(_bad)}: {_bad[:20].tolist()}"
              f"{'...' if len(_bad) > 20 else ''}")
        for _jf in _jump[:6]:
            print(f"    F{_jf}: 臂Δq {_dq[_jf-1]:.0f}° 底盘Δ {_db[_jf-1]:.0f}mm "
                  f"pos_err {pos_err[_jf-1]:.0f}->{pos_err[_jf]:.0f}mm "
                  f"| j1..j6 {np.round(np.degrees(arm[_jf-1]),0).tolist()}"
                  f" -> {np.round(np.degrees(arm[_jf]),0).tolist()}")
    # ---- 臂多分支 beam search (全局一致分支): 底盘沿用 WBC 解, 只重解臂。
    # 单链条会贴限位后被逼单帧翻转 (实测 173°); beam 保留多条分支假设, 提前换到
    # 能走得更远的那条, 在硬步长约束下取得"精度 + 平滑"同时成立。
    if wbc and arm_beam > 0:
        print(f"  臂多分支 beam search (beam={arm_beam}, 硬步长 {spread_max:.0f}°/帧)...")
        arm, pos_err, ori_err = lrt.solve_arm_beam(
            robot, side, Rsel, limR, dx, dy, byaw, tgt, pad_p,
            bp.se2_pose, bp._gripper_pad_fk, bp.limit_aware_resolve,
            beam=arm_beam, step_max_deg=(spread_max if spread_max > 0 else 35.0))
        _dq_b = np.degrees(np.abs(np.diff(arm, axis=0))).max(axis=1)
        print(f"    -> beam 后 max|Δq| {_dq_b.max():.1f}° | 位置 mean {pos_err.mean():.1f}mm "
              f"p95 {np.percentile(pos_err,95):.1f} max {pos_err.max():.1f}mm")
    # ---- 分支切换摊平: 冗余臂在个别帧必须换分支 (否则顶死限位, 误差 260mm+),
    # 但放开后是单帧 100°+ 抽搐。做法: 先对关节轨迹做速率限幅得到平滑"种子",
    # 再用限位感知 IK 逐帧投影回目标 -> 换分支被摊成多帧过渡, 且末端仍贴目标。
    if wbc and spread_max > 0:
        _dq0 = np.degrees(np.abs(np.diff(arm, axis=0))).max(axis=1) if N > 1 else np.zeros(1)
        _bad0 = np.where(_dq0 > spread_max)[0] + 1
        if len(_bad0):
            print(f"  分支过渡摊平: 原始 max|Δq| {_dq0.max():.1f}° -> 限速 {spread_max:.0f}°/帧 "
                  f"(跳变帧 {_bad0.tolist()})")
            for _j in _bad0:
                _ji = int(np.argmax(np.abs(arm[_j] - arm[_j - 1])))
                print(f"    F{_j}: 主导关节 j{_ji+1} "
                      f"{np.degrees(arm[_j-1,_ji]):.0f}°->{np.degrees(arm[_j,_ji]):.0f}° "
                      f"| 前 {np.round(np.degrees(arm[_j-1]),0).tolist()} "
                      f"后 {np.round(np.degrees(arm[_j]),0).tolist()}")
            seeds_full = lrt.rate_limit_joints(arm, np.radians(spread_max))
            # **开环过渡 + 末端落回目标**: 中间帧直接用限速种子 (真机换分支时本来就
            # 只能沿一条可达路径连续走过去, 期间末端短暂偏离目标是物理必然, 不是 bug);
            # 只把窗口最后一帧用 IK 落回目标, 避免整段重解又把过渡改回抽搐。
            for _j in _bad0:
                _R = int(np.ceil(_dq0[_j - 1] / spread_max)) + 2
                _lo = max(1, _j - 1)
                _hi = min(N, _j + _R)
                arm[_lo:_hi] = seeds_full[_lo:_hi]
                _last = _hi - 1
                _a, _pe, _oe = lrt.solve_arm_track(
                    robot, side, Rsel, limR, dx[_last:_hi], dy[_last:_hi], byaw[_last:_hi],
                    [tgt[i] for i in range(_last, _hi)], pad_p[_last:_hi],
                    bp.se2_pose, bp._gripper_pad_fk, bp.limit_aware_resolve,
                    n_local=10, n_rand=0, w_cont=8.0, seed_arm=seeds_full[_last:_hi])
                arm[_last] = _a[0]
                # 窗口内真实跟踪误差 (底盘已配合, 照实记录不掩盖)
                for i in range(_lo, _hi):
                    robot.set_root_pose(bp.se2_pose(dx[i], dy[i], byaw[i]))
                    _p, _Rr = bp._gripper_pad_fk(robot, side, Rsel, arm[i])
                    pos_err[i] = np.linalg.norm(_p - pad_p[i]) * 1000.0
                    _c = (np.trace(tgt[i][1].T @ _Rr) - 1.0) / 2.0
                    ori_err[i] = np.degrees(np.arccos(np.clip(_c, -1.0, 1.0)))
                _bshift = np.linalg.norm(
                    np.stack([dx[_lo + 1:_hi] - dx[_lo:_hi - 1],
                              dy[_lo + 1:_hi] - dy[_lo:_hi - 1]], axis=1), axis=1) * 1000
                print(f"      窗口 F{_lo}-{_last}: err {np.round(pos_err[_lo:_hi], 0).tolist()}mm "
                      f"| 底盘位移/帧 {np.round(_bshift, 0).tolist()}mm")
            base_xy = base_ref + np.stack([dx, dy], axis=1)   # 底盘已被过渡窗口修改
            _dq1 = np.degrees(np.abs(np.diff(arm, axis=0))).max(axis=1)
            print(f"    -> 摊平后 max|Δq| {_dq1.max():.1f}° | 位置 mean {pos_err.mean():.1f}mm "
                  f"max {pos_err.max():.1f}mm (开环过渡段误差已照实计入)")
    if not wbc:
        print("  限位感知 IK 跟踪 (解耦: 底盘固定跟随)...")
        arm, pos_err, ori_err = lrt.solve_arm_track(robot, side, Rsel, limR, dx, dy, byaw,
                                                    tgt, pad_p, bp.se2_pose, bp._gripper_pad_fk,
                                                    bp.limit_aware_resolve)

    # ---- 底盘平滑 (可选) + 臂强连续重解 (总是执行) ----
    # 病根: WBC 逐帧独立解出现「臂关节 180° 分支翻转」(wrist flip), 并被底盘跳变触发
    # (底盘跳 442mm -> 臂补偿 -> 翻转)。对策: ①平滑低维的底盘轨迹 (底盘本就该平滑);
    # ②臂在上一帧解的邻域内局部搜索重解 (solve_arm_track 改为仅首帧用全局起点, 从机制上
    # 杜绝翻转)。目标固定于世界 -> 末端跟踪精度恢复。
    if wbc and not smooth and re_resolve:
        wbc_arm = arm.copy()                 # WBC 的臂解 -> 作为重解种子 (保持分支)
        if post_win >= 3:
            bx, by, byaw_s, _ = lrt.post_smooth_traj(
                base_xy, byaw, arm, win=post_win, passes=2,
                base_step_max=post_base_step, smooth_fn=rg.smooth_traj)
            base_xy = np.stack([bx, by], axis=1)
            byaw = byaw_s
            dx = base_xy[:, 0] - base_ref[0]
            dy = base_xy[:, 1] - base_ref[1]
            # 底盘已被平滑 -> 臂在**新底盘**上重解; 以 WBC 解为种子且**关闭全局随机起点**
            # (n_rand=0): 纯局部 + 强连续, 保持臂分支不变 (否则会跳到 180° 反向等价解)。
            arm, pos_err, ori_err = lrt.solve_arm_track(
                robot, side, Rsel, limR, dx, dy, byaw, tgt, pad_p,
                bp.se2_pose, bp._gripper_pad_fk, bp.limit_aware_resolve,
                n_local=8, n_rand=0, w_cont=10.0, seed_arm=wbc_arm)
        bstep_p = np.linalg.norm(np.diff(base_xy, axis=0), axis=1)
        print(f"  [底盘平滑 win={post_win}+臂局部重解] 底盘步长 max {bstep_p.max()*1000:.0f}mm "
              f"p95 {np.percentile(bstep_p,95)*1000:.0f}mm")

    _dt_solve = time.time() - _t_solve
    print(f"  解算耗时 {_dt_solve:.1f}s ({_dt_solve / max(N, 1) * 1000:.0f} ms/帧, 含摊平)")

    m = bp.traj_metrics(arm)
    viol = int(np.sum(np.any((arm < limR[:, 0] - 1e-6) | (arm > limR[:, 1] + 1e-6), axis=1)))
    bstep = np.linalg.norm(np.diff(base_xy, axis=0), axis=1) if N > 1 else np.zeros(1)
    print(f"  右臂平滑度 max|Δq|={m[0]:.2f}deg  rms|jerk|={m[1]:.3f}deg")
    print(f"  右臂越限帧 {viol}/{N}")
    print(f"  底盘步长 max {bstep.max()*1000:.1f}mm/帧  p95 {np.percentile(bstep,95)*1000:.1f}mm")
    print(f"  IK 位置误差 mm : mean {pos_err.mean():.2f}  p95 {np.percentile(pos_err,95):.2f}  max {pos_err.max():.2f}")
    _worst = np.argsort(pos_err)[::-1][:8]
    print(f"  位置误差最大帧 idx={_worst.tolist()} err_mm={np.round(pos_err[_worst],0).tolist()}")
    print(f"  IK 姿态误差 deg: mean {ori_err.mean():.2f}  p95 {np.percentile(ori_err,95):.2f}  max {ori_err.max():.2f}")

    # ---- 误差归因: ①正常帧 vs 分支过渡窗口 ②底盘系三轴分解 ----
    _dq = np.degrees(np.abs(np.diff(arm, axis=0))).max(axis=1) if N > 1 else np.zeros(1)
    _transit = np.zeros(N, bool)
    for _i in np.where(_dq >= (spread_max - 0.1))[0] if spread_max > 0 else []:
        _transit[_i:_i + 2] = True              # 满速段 ≈ 开环过渡窗口
    _norm = ~_transit
    if _transit.any():
        print(f"  误差归因: 过渡帧 {int(_transit.sum())}/{N} ({(100*_transit.mean()):.0f}%) "
              f"占位置误差总量 {100*np.sum(pos_err[_transit])/max(pos_err.sum(),1e-9):.0f}% | "
              f"正常帧 mean {pos_err[_norm].mean():.1f}mm 过渡帧 mean {pos_err[_transit].mean():.1f}mm")
    # 底盘系三轴误差 (前后/左右/上下): 把世界系误差向量转到该帧底盘朝向
    _axes = np.zeros((N, 3))
    ik_p = np.zeros((N, 3))                  # IK 解对应的世界系 pad 位置 (用于轨迹对比图)
    for _k in range(N):
        robot.set_root_pose(bp.se2_pose(dx[_k], dy[_k], byaw[_k]))
        _pa, _Ra = bp._gripper_pad_fk(robot, side, Rsel, arm[_k])
        ik_p[_k] = _pa
        _e = pad_p[_k] - _pa
        _th = byaw[_k]
        _Rz = np.array([[np.cos(_th), -np.sin(_th), 0], [np.sin(_th), np.cos(_th), 0], [0, 0, 1]])
        _axes[_k] = _Rz.T @ _e
    print(f"  底盘系误差分解 (正常帧): 前后 {np.abs(_axes[_norm,0]).mean()*1000:.1f}mm  "
          f"左右 {np.abs(_axes[_norm,1]).mean()*1000:.1f}mm  "
          f"上下 {np.abs(_axes[_norm,2]).mean()*1000:.1f}mm")
    print(f"  底盘系误差分解 (过渡帧): 前后 {np.abs(_axes[_transit,0]).mean()*1000:.1f}mm  "
          f"左右 {np.abs(_axes[_transit,1]).mean()*1000:.1f}mm  "
          f"上下 {np.abs(_axes[_transit,2]).mean()*1000:.1f}mm")
    # ---- 指标落盘 (ik_only 也保存, 便于参数扫描对比) ----
    _dump_metrics({
        "task": "chairbottle_large_range",
        "config": {"stride": stride, "n_frames": int(N), "wbc": wbc,
                   "w_base": w_base, "base_range": base_range, "use_yaw": use_yaw,
                   "smooth": smooth, "re_resolve": re_resolve,
                   "w_cont": w_cont, "w_bcont": w_bcont,
                   "base_smooth_win": base_smooth, "post_win": post_win},
        "target_clean": {"n_outlier_frames": int(len(bad))},
        "base": {"travel_m": float(np.linalg.norm(np.diff(base_xy, axis=0), axis=1).sum()),
                 "step_max_mm": float(bstep.max() * 1000),
                 "step_p95_mm": float(np.percentile(bstep, 95) * 1000)},
        "arm": {"max_dq_deg": float(m[0]), "rms_jerk_deg": float(m[1]),
                "limit_viol_frames": int(viol)},
        "ik_pos_err_mm": {"mean": float(pos_err.mean()),
                          "p95": float(np.percentile(pos_err, 95)),
                          "max": float(pos_err.max())},
        "ik_ori_err_deg": {"mean": float(ori_err.mean()),
                           "p95": float(np.percentile(ori_err, 95)),
                           "max": float(ori_err.max())},
    })
    if ik_only:
        return None
    arm = rg.smooth_traj(arm, 5, 2)   # 最终轻平滑 (零相位, 不引入滞后)

    # ---- 可视化: 底盘地面路径 + 手部目标标记/路径 ----
    lrt.add_path_markers(scene, rg.create_box, base_xy, base_ref)
    marker = lrt.TargetMarker(scene, pad_p, rg.create_box)

    for j in joints:
        j.set_drive_property(stiffness=rg.ARM_STIFF * stiff_scale, damping=rg.ARM_DAMP)
    for t in ("torso_joint1", "torso_joint2", "torso_joint3", "torso_joint4"):
        if t in jmap:
            jmap[t].set_drive_target(0.0)

    def set_targets(k):
        for i in range(6):
            jmap[f"right_arm_joint{i+1}"].set_drive_target(float(arm[k, i]))
        jmap["right_gripper_finger_joint1"].set_drive_target(float(grip[k, 0]))
        jmap["right_gripper_finger_joint2"].set_drive_target(float(grip[k, 1]))

    set_targets(0)
    robot.set_root_pose(bp.se2_pose(dx[0], dy[0], byaw[0]))
    rg.step_sim(scene, robot, 200)

    # ---- 相机: 自动布置固定机位 (正面|侧面) + 数据集真实第一视角 + 跟随视角 ----
    fixed, ctr = lrt.auto_cameras(scene, rg.look_at_pose, base_xy, pad_p)
    ego = scene.add_camera(name="ego", width=480, height=360, fovy=np.deg2rad(75),
                           near=0.02, far=500)
    track = scene.add_camera(name="track", width=480, height=360, fovy=np.deg2rad(50),
                             near=0.05, far=500)
    cams = [fixed[0], fixed[1], ego, track]

    def update_cams(k):
        # 第一视角 (数据集真实 ego 相机, 看世界): 用相机在 SLAM 世界系的位姿 (OpenCV 约定
        # z=前/y=下)。沿光轴后拉 EGO_BACK、竖直抬高 EGO_UP 以取景更全, 视线方向保持平行；
        # 相机随底盘世界位置无关 —— 它固定在"人/世界"侧, 不跟着机器人走。
        fwd = R_c2w[k] @ np.array([0.0, 0.0, 1.0])       # 光轴 = +z
        up = R_c2w[k] @ np.array([0.0, -1.0, 0.0])       # 上 = -y
        eye = t_c2w[k] - fwd * EGO_BACK + np.array([0.0, 0.0, EGO_UP])
        ego.entity.set_pose(rg.look_at_pose(eye, eye + fwd, up=up))
        # 跟随视角: 站在机器人斜前方看其正面/夹爪
        b = base_xy[k]
        track.entity.set_pose(rg.look_at_pose([b[0] - 1.6, b[1] + 1.9, 1.7],
                                              [b[0], b[1] + 0.35, 1.0]))

    def render4(k):
        update_cams(k)
        scene.update_render()
        for c in cams:
            c.take_picture()
        imgs = [(np.clip(c.get_picture("Color")[:, :, :3], 0, 1) * 255).astype(np.uint8) for c in cams]
        return np.concatenate([np.concatenate(imgs[:2], axis=1),
                               np.concatenate(imgs[2:4], axis=1)], axis=0)

    STEPS = phys_steps
    frames = []
    # 物理跟随实测: IK 解是"运动学理想", PD 驱动能否跟上要看执行层。逐帧记录
    # 实际 pad 位姿 vs 目标, 与 IK 层误差对比即可区分"解不准"和"动力跟不上"。
    phys_err = np.zeros(N); phys_ori = np.zeros(N)
    phys_err_next = np.zeros(N)      # 与"下一帧目标"的距离 -> 判断是否为一拍滞后
    phys_p = np.zeros((N, 3))        # 物理执行后的真实 pad 位置 (轨迹对比图)
    _t_phys = time.time()
    for k in range(N):
        robot.set_root_pose(bp.se2_pose(dx[k], dy[k], byaw[k]))
        marker.update(pad_p[k])
        set_targets(k)
        rg.step_sim(scene, robot, STEPS)
        _p, _R = bp._gripper_pad_fk(robot, side, Rsel,
                                    robot.get_qpos()[np.array(Rsel)])
        phys_p[k] = _p
        phys_err[k] = float(np.linalg.norm(_p - pad_p[k])) * 1000.0
        phys_err_next[k] = float(np.linalg.norm(_p - pad_p[min(k + 1, N - 1)])) * 1000.0
        _c = (np.trace(tgt[k][1].T @ _R) - 1.0) / 2.0
        phys_ori[k] = float(np.degrees(np.arccos(np.clip(_c, -1.0, 1.0))))
        frames.append(render4(k) if not phys_only else None)
        if (k + 1) % 20 == 0:
            print(f"  帧 {k+1}/{N}")

    print(f"\n  物理跟随 vs IK 理想 (mm): 物理 mean {phys_err.mean():.1f} p95 "
          f"{np.percentile(phys_err,95):.1f} max {phys_err.max():.1f}  |  "
          f"IK mean {pos_err.mean():.1f} p95 {np.percentile(pos_err,95):.1f} "
          f"max {pos_err.max():.1f}")
    print(f"  物理姿态 vs IK 理想 (deg): 物理 mean {phys_ori.mean():.2f} max {phys_ori.max():.2f}  |  "
          f"IK mean {ori_err.mean():.2f} max {ori_err.max():.2f}")
    if _transit.any():
        print(f"  物理跟随分解: 正常帧 mean {phys_err[_norm].mean():.1f}mm "
              f"p95 {np.percentile(phys_err[_norm], 95):.1f}mm | "
              f"过渡帧 mean {phys_err[_transit].mean():.1f}mm "
              f"(占物理误差总量 {100*np.sum(phys_err[_transit])/max(phys_err.sum(),1e-9):.0f}%)")
    _lag_hit = float(np.mean(phys_err_next < phys_err))
    print(f"  滞后检验: 实际末端更接近**下一帧**目标的比例 {_lag_hit*100:.0f}% "
          f"(≈50%=无滞后/随机, >70%=明显滞后一拍) | 对下一帧 mean {phys_err_next.mean():.1f}mm "
          f"vs 对当前帧 {phys_err.mean():.1f}mm")
    _tgt_step = np.linalg.norm(np.diff(pad_p, axis=0), axis=1) * 1000
    print(f"  目标本身帧间位移: mean {_tgt_step.mean():.1f}mm p95 {np.percentile(_tgt_step,95):.1f}mm "
          f"max {_tgt_step.max():.1f}mm")
    _dt_phys = time.time() - _t_phys
    print(f"  物理仿真耗时 {_dt_phys:.1f}s ({_dt_phys / max(N, 1) * 1000:.0f} ms/帧, {STEPS} 子步)")

    # ---- 轨迹 vs 跟随 对比图 (目标 / IK 解 / 物理执行 三线叠加) ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    _plot_follow(os.path.join(RESULTS_DIR, "chairbottle_follow_compare.png"),
                 pad_p, ik_p, phys_p, base_xy, pos_err, ori_err,
                 phys_err, phys_ori, _transit)

    if not phys_only:
        imageio.mimsave(OUT_GIF, frames, fps=10, loop=0)
        print(f"\n✓ chairbottle 大范围移动 R1 仿真 GIF -> {OUT_GIF} ({len(frames)} 帧)")
        return OUT_GIF
    print("\n(phys-only: 跳过渲染与 GIF 保存)")
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="chairbottle 右手大范围移动 → R1 仿真渲染 (A 方案)")
    ap.add_argument("--stride", type=int, default=1, help="帧下采样步长 (越大越快)")
    ap.add_argument("--ik-only", action="store_true", help="只做 IK 质检, 不渲染")
    ap.add_argument("--base-smooth", type=int, default=None, help=f"底盘平滑窗口 (默认 {BASE_SMOOTH_WIN}, 0=不平滑)")
    ap.add_argument("--wbc", dest="wbc", action="store_true", default=True, help="全身 IK (底盘+臂联合, 默认)")
    ap.add_argument("--no-wbc", dest="wbc", action="store_false", help="关闭全身 IK, 用旧的解耦方案")
    ap.add_argument("--w-base", type=float, default=None,
                    help="WBC 底盘偏移正则权重; 不传=auto(标定稳健值 12.0)")
    ap.add_argument("--base-range", type=float, default=None,
                    help="WBC 底盘相对参考的最大偏移 (m); 不传=auto(标定稳健值 1.0)")
    ap.add_argument("--no-yaw", dest="use_yaw", action="store_false", default=True, help="WBC 关闭底盘 yaw 自由度")
    ap.add_argument("--smooth", dest="smooth", action="store_true", default=False, help="WBC 后做时序平滑 (离线 MPC, 默认关)")
    ap.add_argument("--no-smooth", dest="smooth", action="store_false", help="关闭时序平滑 (默认)")
    ap.add_argument("--w-smooth", type=float, default=2.0, help="时序平滑权重 (越大越平滑)")
    ap.add_argument("--post-win", type=int, default=11, help="输出后处理平滑窗口 (0/1 关闭); 对底盘+臂做零相位滑动平均")
    ap.add_argument("--post-base-step", type=float, default=None, help="后处理底盘逐帧限速 (m/帧, 如 0.08)")
    ap.add_argument("--post-arm-step", type=float, default=None, help="后处理臂关节逐帧限速 (rad/帧)")
    ap.add_argument("--re-resolve", dest="re_resolve", action="store_true", default=False,
                    help="WBC 后对臂做局部重解 (默认关: WBC 直接出结果更准)")
    ap.add_argument("--w-cont", type=float, default=3.0, help="WBC 臂帧间连续性权重 (越大越平滑)")
    ap.add_argument("--posture-weight", type=float, default=0.0,
                    help="WBC 零空间姿态正则 (把关节拉向限位中点, 防贴限位后翻分支)")
    ap.add_argument("--joint-step-max", type=float, default=180.0,
                    help="WBC 臂关节帧间硬步长上界 (deg/帧)")
    ap.add_argument("--base-step-max", type=float, default=0.05,
                    help="WBC 底盘偏移帧间硬步长上界 (m/帧)")
    ap.add_argument("--spread-max", type=float, default=25.0,
                    help="分支切换摊平限速 (deg/帧, 0=关闭); 消除单帧手腕翻转")
    ap.add_argument("--arm-beam", type=int, default=0,
                    help="臂多分支 beam search 宽度 (0=关闭); 全局一致分支选择")
    ap.add_argument("--limit-weight", type=float, default=1.0,
                    help="WBC 关节限位裕度惩罚权重 (越大越早避开限位)")
    ap.add_argument("--limit-margin", type=float, default=20.0,
                    help="WBC 关节限位裕度角 (deg); 越大越远离限位")
    ap.add_argument("--phys-only", action="store_true", default=False,
                    help="只跑物理跟随测量, 不渲染 (快速诊断执行层误差)")
    ap.add_argument("--phys-steps", type=int, default=40,
                    help="每帧物理子步数 (40=0.16s/帧); 加大可测'时间是否足够'")
    ap.add_argument("--stiff-scale", type=float, default=1.0,
                    help="臂 PD 刚度倍数; 加大可测'刚度是否不足'")
    ap.add_argument("--w-bcont", type=float, default=None,
                     help="WBC 底盘帧间连续性权重; 不传=auto(标定稳健值 5.0)")
    ap.add_argument("--n-local", type=int, default=2, help="WBC 每帧热启动邻域扰动起点数")
    ap.add_argument("--n-rand", type=int, default=1, help="WBC 每帧全局随机起点数")
    ap.add_argument("--max-nfev", type=int, default=150, help="每起点 least_squares 最大迭代")
    a = ap.parse_args()
    main(stride=a.stride, ik_only=a.ik_only, base_smooth=a.base_smooth,
         wbc=a.wbc, w_base=a.w_base, base_range=a.base_range, use_yaw=a.use_yaw,
         smooth=a.smooth, w_smooth=a.w_smooth,
         post_win=a.post_win, post_base_step=a.post_base_step, post_arm_step=a.post_arm_step,
         re_resolve=a.re_resolve, w_cont=a.w_cont, w_bcont=a.w_bcont,
         posture_weight=a.posture_weight, joint_step_max=a.joint_step_max,
         base_step_max=a.base_step_max, spread_max=a.spread_max, arm_beam=a.arm_beam,
         limit_weight=a.limit_weight, limit_margin=a.limit_margin,
         phys_only=a.phys_only, phys_steps=a.phys_steps, stiff_scale=a.stiff_scale,
         n_local=a.n_local, n_rand=a.n_rand, max_nfev=a.max_nfev)
