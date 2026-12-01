#!/usr/bin/env python3
"""cb_svd_retarget.py — chairbottle 右手 SVD 重定向 (纯 numpy, 不依赖 dex_retargeting)。

设计依据 (对齐 Ego-Video-to-SIM compute_analytical_gripper_pose, 见
trajectory_optimization/data_loader.py L422-476):
  - 输入 MANO 三点: wrist(j0) / 拇指尖(j4) / 食指尖(j8)
  - 指关节 = clip((||j4-j8|| - FINGER_BASE_DIST)/2, 0, GRIP_MAX)
  - 夹爪旋转 = 加权 SVD(Procrustes), Y 轴(开合方向)权重更高
  - 夹爪位置 = 指尖中点 - R @ finger_mid_in_gripper

坐标链 (chairbottle 无 GLB, 无 RAS; 用 HaWoR 自身 SLAM 米制世界系):
  model_joints (相机系) --R_c2w/t_c2w--> SLAM 世界(米) --Rx_hand=R_AXIS--> SAPIEN-like 世界

输出: _scratch/chairbottle/cb_right_targets.npz
  pos (N,3) / rot (N,3,3) / grip (N,2) / valid (N,)
"""
import os
import sys
import numpy as np

sys.path.insert(0, "/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts")
from large_range_track import realign_slam_segments   # SLAM 段不连续对齐 (复用通用内核)

CB = "/cto_studio/linzhengan/mano_ws/output/mano/chairbottle"
OUT_DIR = "/cto_studio/linzhengan/3d_ws/_scratch/chairbottle"

FINGER_BASE_DIST = 0.026906   # 夹爪两指基距 (对齐 physics_utils.py)
GRIP_MAX = 0.05
W_Y = 5.0                     # 开合方向权重 (对齐 SVD 函数)

# 手部坐标系 -> SAPIEN (与 hand_track/common.py 一致)
R_X = np.diag([1.0, -1.0, -1.0])                                   # Rx_hand
R_AXIS = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64)  # GLB->SAPIEN

# 夹爪指关节在 gripper_link 系的指根位置/方向 (对齐 physics_utils.py)
_F1_ORIGIN = np.array([0.0, 0.0, 0.0])  # 占位, 见下注释
_F1_AXIS = np.array([0.0, 1.0, 0.0])


def _fk_pad_finger_offsets():
    """两指根在 gripper_link 系的偏移 (近似: 沿开合轴 ±base/2)。"""
    return (np.array([0.0, -FINGER_BASE_DIST / 2, 0.0]),
            np.array([0.0, +FINGER_BASE_DIST / 2, 0.0]))


def svd_gripper_pose(wrist, f1, f2, prefix="right"):
    """MANO 三点 -> 夹爪位姿 (pos, R, joint1, joint2)。对齐 compute_analytical_gripper_pose。"""
    v_finger = f2 - f1
    finger_dist = float(np.linalg.norm(v_finger))
    required_open_sum = finger_dist - FINGER_BASE_DIST
    jv = max(0.0, min(GRIP_MAX, required_open_sum / 2))

    finger_mid = (f1 + f2) / 2
    pointing = finger_mid - wrist
    pointing = pointing / max(np.linalg.norm(pointing), 1e-6)

    y_sign = 1.0 if prefix == "right" else -1.0
    opening = y_sign * v_finger / max(finger_dist, 1e-6)

    gx = np.array([1.0, 0.0, 0.0]); gy = np.array([0.0, 1.0, 0.0])
    W = np.diag([1.0, W_Y])
    A = np.column_stack([gx, gy]) @ W
    B = np.column_stack([pointing, opening]) @ W
    H = A @ B.T
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    root_R = Vt.T @ np.diag([1.0, 1.0, np.sign(d)]) @ U.T

    o1, o2 = _fk_pad_finger_offsets()
    f1_in = o1 + _F1_AXIS * jv
    f2_in = o2 + _F1_AXIS * jv
    mid_in = (f1_in + f2_in) / 2
    root_pos = finger_mid - root_R @ mid_in
    return root_pos, root_R, jv


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    J = np.load(os.path.join(CB, "hawor/tracks_0_592/model_joints.npy"))       # (2,N,21,3)
    d = np.load(os.path.join(CB, "hawor/reconstruction/hawor_results_0_592.npz"))
    Rc, tc = d["R_c2w"], d["t_c2w"].copy()                                     # (N,3,3),(N,3)
    # SLAM 世界系段不连续修复: 相机平移在个别帧粘滞跳变 (F450 跳 386mm) 会原样传到
    # 手部世界轨迹 -> 目标 teleport。对齐后相机与手部轨迹连续 (ego 视角一并受益)。
    tc, _jumps = realign_slam_segments(tc)
    print(f"  SLAM 段对齐: 跳变帧 {_jumps}")
    N = J.shape[1]
    h = 1  # 右手

    # 无效帧识别: HaWoR 个别帧无重建 (**相机系原始关节全零**), 但 pred_valid 未标记 ->
    #   自行识别并在**原始关节上**插值补齐, 再变换。这是"摆腕乱跳"的真根因:
    #   对全零关节做 SVD -> 姿态随机跳。(对齐上游"插值补齐无效帧"。)
    jw_cam = J[h]                                                              # (N,21,3)
    zero_mask = np.all(np.abs(jw_cam.reshape(N, -1)) < 1e-12, axis=1)
    good = np.where(~zero_mask)[0]
    print(f"chairbottle 右手 SVD 重定向: {N} 帧, 无效帧(关节全零) {int(zero_mask.sum())}")
    for k in np.where(zero_mask)[0]:
        lo = good[good < k]; hi = good[good > k]
        if len(lo) and len(hi):
            a, b = int(lo[-1]), int(hi[0])
            t = (k - a) / (b - a)
            jw_cam[k] = jw_cam[a] * (1 - t) + jw_cam[b] * t      # 线性插值补齐
        elif len(lo):
            jw_cam[k] = jw_cam[int(lo[-1])]
        elif len(hi):
            jw_cam[k] = jw_cam[int(hi[0])]

    # 1) 相机系 -> SLAM 世界 (米)
    jw_slam = np.einsum("nij,nkj->nki", Rc, jw_cam) + tc[:, None, :]           # (N,21,3)
    # 2) SLAM 世界系即 z-up 右手系, 直接作为任务世界 (chairbottle 无 GLB, 不需 R_AXIS 换轴)
    #    取舍: chairbottle 缺 GLB/RAS, 用 HaWoR SLAM 米制世界系自洽; z 为高度。
    jw = jw_slam                                                              # (N,21,3)

    pos = np.zeros((N, 3)); rot = np.zeros((N, 3, 3)); grip = np.zeros((N, 2))
    for k in range(N):
        p, R, jv = svd_gripper_pose(jw[k, 0], jw[k, 4], jw[k, 8], "right")
        pos[k] = p; rot[k] = R; grip[k] = [jv, jv]

    valid = ~np.isnan(pos[:, 0])

    # 姿态平滑度自查 (证据): 无效帧补齐后, 帧间跳变应远小于真实运动尺度
    def _geo(a, b):
        c = (np.trace(a.T @ b) - 1.0) / 2.0
        return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    dd = np.array([_geo(rot[k - 1], rot[k]) for k in range(1, N) if valid[k] and valid[k - 1]])
    print(f"  姿态帧间跳变: max {dd.max():.1f}°, >30° 帧 {int((dd > 30).sum())} "
          f"(补齐前为 max 179.9° / >90° 10 帧)")

    print(f"  有效帧 {int(valid.sum())}/{N}")
    for axis, nm in enumerate("xyz"):
        v = pos[valid, axis]
        print(f"  夹爪 pos {nm}: {v.min():.2f}~{v.max():.2f} m (幅度 {np.ptp(v):.2f})")
    print(f"  grip 开合: {grip[valid,0].min():.4f}~{grip[valid,0].max():.4f} m")
    # 一并保存**已对齐**的相机外参, 供 sim 的 ego 第一视角使用 (与本脚本同一世界系)
    np.savez(os.path.join(OUT_DIR, "cb_right_targets.npz"),
             pos=pos, rot=rot, grip=grip, valid=valid,
             R_c2w=Rc, t_c2w=tc)
    print(f"  ✓ 已保存 {OUT_DIR}/cb_right_targets.npz (含已对齐相机外参)")


if __name__ == "__main__":
    main()
