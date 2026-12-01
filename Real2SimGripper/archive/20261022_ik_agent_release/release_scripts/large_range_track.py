#!/usr/bin/env python3
"""large_range_track.py — 大范围移动任务的**通用内核** (与具体数据集解耦)。

背景: chairbottle / 后续大范围数据集 都需要"底盘跟随手部 + 限位感知 IK + 多机位渲染"。
本模块只保留其中**与任务无关**的部分; 任务脚本只负责喂数据 (世界系目标位姿序列) 并调用它。

泛化点 (均从机器人运动学/数据自动推导, 无任何按任务的硬编码或手工标定):
  - comfort_frame(): 采样机器人工作空间, 自动求「底盘偏置」与「手高对齐中心」
  - fit_height():    把任意高度的手序列平移到机器人舒适工作高度 (带工作空间夹取)
  - track_base():    底盘跟随手部水平投影 (世界系) —— 大范围移动的核心
  - solve_arm_track(): 限位感知 IK, 逐帧多起点 + 连续性优选 (通用, 接任意目标序列)
  - add_path_markers()/auto_cameras()/ego_cam_pose(): 可视化与相机自动布置

坐标/约定: 本模块不含机器人常量, 一律由调用方传入 (se2_pose / fk_pad / resolve 等原语)。
"""
import numpy as np
import sapien.core as sapien


# ============================================================
# 1. 工作空间 / 舒适帧 (泛化: 免手工标定)
# ============================================================
def comfort_frame(robot, side, sel, lim, fk_pad, n=8000,
                  reach_lo=0.20, reach_hi=0.60, seed=0, forward=(0.0, 1.0)):
    """采样机器人工作空间, 自动求底盘偏置与手高对齐中心。

    底盘偏置 = 肩部水平位置 + 机器人前方(forward)方向 * 舒适前伸距离。
      - 「手→底盘」向量由此恒定, 落在臂舒适区 (避免整体出可达域);
      - 取**前方**而非工作空间质心, 因为质心会把工作点偏到机器人侧面
        (肩本身偏侧), 导致第一视角/自然作业姿态不合理。
      - forward 为机器人基座系的前方单位向量 (机器人约定常量, 与任务无关)。

    返回 dict: base_off(2,), z_center(float), head_z, ws_z, shoulder_rel
    """
    rng = np.random.default_rng(seed)
    Q = rng.uniform(lim[:, 0], lim[:, 1], size=(n, 6))
    base_p = np.asarray(robot.get_root_pose().p, np.float64)
    shoulder = robot.find_link_by_name(f"{side}_arm_link1").get_entity_pose().p
    P = np.array([fk_pad(robot, side, sel, q)[0] for q in Q])
    rel = P - base_p
    d = np.linalg.norm(P - shoulder, axis=1)
    m = (d > reach_lo) & (d < reach_hi)
    if m.sum() < 50:                       # 兜底: 放松半径条件
        m = d < reach_hi
    sh_rel = shoulder - base_p
    reach_front = 0.5 * (reach_lo + reach_hi)            # 底座前伸 = 臂舒适带中心 (位置+姿态都最有余量)
    fwd = np.asarray(forward, np.float64)
    fwd = fwd / np.linalg.norm(fwd)
    base_off = sh_rel[:2] + fwd * reach_front
    z_center = float(rel[m].mean(0)[2])
    head_z = float(robot.find_link_by_name("torso_link4").get_entity_pose().p[2]) + 0.15
    return {"base_off": base_off, "z_center": z_center, "head_z": head_z, "forward": fwd,
            "ws_z": (float(rel[:, 2].min()), float(rel[:, 2].max())),
            "shoulder_rel": sh_rel}


def fit_height(pos, z_center, ws_z, margin=0.10):
    """把手序列整体平移, 使其高度中位对齐 z_center; 并夹取到工作空间 z 范围内。"""
    pos = pos.copy()
    zc = 0.5 * (pos[:, 2].min() + pos[:, 2].max())
    shift = z_center - zc
    lo, hi = ws_z[0] + margin, ws_z[1] - margin
    if pos[:, 2].min() + shift < lo:       # 顶到下限则上移
        shift = lo - pos[:, 2].min()
    if pos[:, 2].max() + shift > hi:       # 顶到上限则下移
        shift = hi - pos[:, 2].max()
    pos[:, 2] += shift
    return pos, float(shift)


# ============================================================
# 2. 底盘跟随 (泛化: 任意世界系手部轨迹)
# ============================================================
def track_base(pos_xy, base_off, base_ref_xy, smooth_win=0, smooth_fn=None):
    """底盘跟随手部水平投影: base = hand_xy - base_off。

    smooth_win>0 时对底盘水平轨迹做零相位对称滑动平均 (需传 smooth_fn, 如 rg.smooth_traj),
    抑制逐帧跟随的抖动; 平滑后底盘不再严格等于手投影, 残差由手臂吸收 (IK 仍逐帧解)。
    返回 (base_xy, dx, dy); dx/dy 相对初始底盘。
    """
    base_xy = pos_xy - base_off
    if smooth_win and smooth_win >= 3 and smooth_fn is not None:
        base_xy = smooth_fn(base_xy, smooth_win, 1)
    return base_xy, base_xy[:, 0] - base_ref_xy[0], base_xy[:, 1] - base_ref_xy[1]


# ============================================================
# 3. 限位感知 IK 跟踪 (泛化: 逐帧多起点 + 连续性优选)
# ============================================================
def solve_arm_track(robot, side, sel, lim, dx, dy, byaw, tgt, pad_p,
                    se2_pose, fk_pad, resolve, n_local=10, n_rand=10,
                    w_cont=2.0, w_ori=8.0, seed=0, seed_arm=None):
    """对整条目标序列做限位感知 IK (位置 + 完整姿态)。

    每帧: 以上一帧解 + 小扰动为主 (保连续), 辅以随机全局起点 (逃局部极小)。
    候选综合打分 (越小越好):
      score = 位置误差(mm) + w_ori * 姿态测地误差(deg) + w_cont * max|q-q_prev|(deg)
    - 位置与姿态**同时**计入, 避免"位置对但朝向 180° 反了"这类退化解被选中;
    - 加连续性项, 避免冗余自由度下的分支跳变 (100°+ 帧间跳)。
    seed_arm: 可选 (N,6) 外部初值 (如 WBC 解)。给定后逐帧热启动用 seed_arm[k],
      配合 n_rand=0 即为「纯局部、强连续」重解 —— 用于底盘平滑后保持臂分支不变
      (全局随机起点会跳到 180° 反向的等价分支, 是臂大跳的来源)。
    返回 (arm(N,6), pos_err(N,) mm, ori_err(N,) deg)。
    """
    N = len(pad_p)
    rng = np.random.default_rng(seed)
    arm = np.zeros((N, 6)); pos_err = np.zeros(N); ori_err = np.zeros(N)

    def score_cand(qc, k):
        p, R = fk_pad(robot, side, sel, qc)
        pe = float(np.linalg.norm(p - pad_p[k])) * 1000.0
        R0 = tgt[k][1]
        c = (np.trace(R0.T @ R) - 1.0) / 2.0
        oe = float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
        return pe, oe

    def solve_best(k, prev):
        starts = []
        if seed_arm is not None:
            # 外部种子 (如速率限幅后的关节轨迹): 每帧都作为一个起点,
            # 让链条能沿着"摊平后的过渡"走, 而不是只认上一帧解。
            sk = np.asarray(seed_arm, float)[k]
            starts.append(sk)
            starts += [sk + rng.normal(0, 0.06, 6) for _ in range(max(2, n_local // 2))]
        if prev is not None:
            starts.append(prev)
            starts += [prev + rng.normal(0, 0.12, 6) for _ in range(n_local)]
        starts += [rng.uniform(lim[:, 0], lim[:, 1]) for _ in range(n_rand)]
        robot.set_root_pose(se2_pose(dx[k], dy[k], byaw[k]))
        best, best_s, best_pair = None, 1e18, (1e18, 1e18)
        for s0 in starts:
            qc = resolve(robot, side, sel, s0, lim[:, 0], lim[:, 1], target=tgt[k], seed=s0)
            pe, oe = score_cand(qc, k)
            s = pe + w_ori * oe
            if prev is not None:
                s += w_cont * float(np.degrees(np.abs(qc - prev)).max())
            if s < best_s:
                best_s, best, best_pair = s, qc, (pe, oe)
        return best, best_pair

    prev0 = None if seed_arm is None else np.asarray(seed_arm, float)[0]
    arm[0], (pos_err[0], ori_err[0]) = solve_best(0, prev0)
    for k in range(1, N):
        # 链式: 从**刚解出的上一帧**局部搜索, 保证每帧解是上一帧的局部延续
        # (从机制上消除冗余分支跳变)。若提供 seed_arm, 额外把 seed_arm[k] 作为一个
        # 起点 —— 用于"分支过渡摊平"后把种子拉回目标 (见 rate_limit_joints)。
        arm[k], (pos_err[k], ori_err[k]) = solve_best(k, arm[k - 1])
    return arm, pos_err, ori_err


def rate_limit_joints(arm, step_max):
    """关节轨迹速率限幅 (前后双向), 把单帧大跳变摊成多帧线性过渡。

    背景: 冗余臂在个别帧必须切换分支 (实测 j6 +165°→-157°, 物理上等价于 -38°,
    但限位 ±165° 不允许穿过 180°, 只能绕 0 走 322°)。硬步长上界会把链条锁死在
    坏分支 (误差 267mm); 放开又会单帧 126° 抽搐。正解是**允许换分支但把过渡摊开**:
    先对关节轨迹做速率限幅得到平滑"种子", 再用 IK 逐帧投影回目标。

    arm: (N,6) 弧度; step_max: 每帧最大变化 (弧度)。
    返回 (N,6) 限幅后的关节轨迹 (仅作 IK 种子, 不保证末端精度)。
    """
    q = np.array(arm, float, copy=True)
    N = len(q)
    if N < 2:
        return q
    for k in range(1, N):                      # 前向
        q[k] = np.clip(q[k], q[k - 1] - step_max, q[k - 1] + step_max)
    for k in range(N - 2, -1, -1):             # 反向 (对称, 避免整体偏移)
        q[k] = np.clip(q[k], q[k + 1] - step_max, q[k + 1] + step_max)
    return q


def solve_arm_beam(robot, side, sel, lim, dx, dy, byaw, tgt, pad_p,
                   se2_pose, fk_pad, resolve, beam=6, n_seed=10,
                   w_ori=8.0, w_move=1.5, w_limit=2.0, w_posture=0.5,
                   step_max_deg=35.0, seed=0):
    """臂的**多分支 beam search** (全局一致分支 + 硬步长 + 姿态正则)。

    为什么需要 (单链条的固有病): 逐帧链式局部搜索只会沿着一条分支走, 一旦某个关节
    贴到限位 (实测 F213 j4=-165°、j5=88°), 下一帧只能跳到**完全不同的分支**
    (实测 j1 42°→-132°, 单帧 173°) 才能跟上目标 —— 机器上不可执行。反之用硬步长
    锁死又会导致够不到 (误差 260mm+)。

    beam search 的思路: 每帧保留 B 条**不同分支**的假设, 各自从上一帧对应假设局部
    求解, 用「跟踪误差 + 姿态误差 + 步长代价」累加打分, 保留最优 B 条; 最后回溯。
    这样在还没贴近限位之前, 若有另一条分支能让后续走得更远, 它会胜出 ——
    即**提前**换到好分支, 而不是被逼到限位后突然翻。

    step_max_deg: 相邻帧单关节硬步长上限 (超过则该转移不可行, 直接剪枝)。
    返回 (arm(N,6), pos_err(N,)mm, ori_err(N,)deg)。
    """
    N = len(pad_p)
    rng = np.random.default_rng(seed)
    q_pref = 0.5 * (lim[:, 0] + lim[:, 1])
    q_margin = np.radians(12.0)

    def _barrier(q):
        below = np.maximum(0.0, (lim[:, 0] + q_margin) - q)
        above = np.maximum(0.0, q - (lim[:, 1] - q_margin))
        return np.concatenate([below, above])

    def _set_base(k):
        robot.set_root_pose(se2_pose(dx[k], dy[k], byaw[k]))

    def _eval(k, q):
        _set_base(k)
        p, R = fk_pad(robot, side, sel, q)
        pe = float(np.linalg.norm(p - pad_p[k])) * 1000.0
        R0 = tgt[k][1]
        c = (np.trace(R0.T @ R) - 1.0) / 2.0
        oe = float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
        return pe, oe

    def _resolve(k, q0):
        _set_base(k)
        return resolve(robot, side, sel, q0, lim[:, 0], lim[:, 1],
                       target=tgt[k], seed=q0)

    def _frame_cost(k, q):
        pe, oe = _eval(k, q)
        pen = (w_limit * float(np.linalg.norm(_barrier(q)))
               + w_posture * float(np.linalg.norm(q - q_pref)))
        return pe + w_ori * oe + pen, pe, oe

    def _dedup(cands, keep):
        """按 20° 量化去重, 保留代价最小的 keep 条。cands: [(cost, q, pe, oe, parent)]"""
        cands = sorted(cands, key=lambda t: t[0])
        out, seen = [], set()
        for c in cands:
            key = tuple(np.round(np.degrees(c[1]) / 20.0).astype(int).tolist())
            if key in seen:
                continue
            seen.add(key)
            out.append(c)
            if len(out) >= keep:
                break
        return out

    # 第 0 帧: 全局多种子
    c0 = []
    for _ in range(n_seed):
        q = _resolve(0, rng.uniform(lim[:, 0], lim[:, 1]))
        cost, pe, oe = _frame_cost(0, q)
        c0.append((cost, q, pe, oe, -1))
    level0 = _dedup(c0, beam)

    levels = [level0]
    parents = []
    for k in range(1, N):
        new = []
        for bi, (cost_prev, q_prev, _pe, _oe, _p) in enumerate(levels[-1]):
            q = _resolve(k, q_prev)
            cost, pe, oe = _frame_cost(k, q)
            dq = float(np.degrees(np.abs(q - q_prev)).max())
            if dq > step_max_deg:
                continue                        # 硬步长: 该转移不可行
            new.append((cost_prev + cost + w_move * dq, q, pe, oe, bi))
        if not new:                             # 全灭 -> 允许全局重启兜底
            for _ in range(n_seed):
                q = _resolve(k, rng.uniform(lim[:, 0], lim[:, 1]))
                cost, pe, oe = _frame_cost(k, q)
                new.append((cost, q, pe, oe, -1))
        levels.append(_dedup(new, beam))

    # 回溯最优路径
    arm = np.zeros((N, 6)); pos_err = np.zeros(N); ori_err = np.zeros(N)
    bi = int(np.argmin([c[0] for c in levels[-1]]))
    for k in range(N - 1, -1, -1):
        cost, q, pe, oe, par = levels[k][bi]
        arm[k] = q; pos_err[k] = pe; ori_err[k] = oe
        bi = par if par >= 0 else 0
    return arm, pos_err, ori_err


# ============================================================
# 3a. WBC 参数自动选择 (泛化: 免按轨迹手工调参)
# ============================================================
# 标定依据 (chairbottle, 4 档可达性难度 × 4 组 w_base, 见
# results/chairbottle_wbc_adaptive_calib.json): 折中最优在每个难度档**稳定落在
# w_base≈12, w_bcont≈5**。
#
# 为什么不需要"按轨迹分别调参": 泛化职责已由本模块的自动归一化承担 ——
#   comfort_frame 自动定底盘偏置/手高中心, fit_height 把手高夹进舒适区,
#   track_base 让底盘严格跟随手部水平投影。三者合起来把"剩余压力"压得很小,
#   实测压力代理 (目标到工作空间的间隙) 不随难度单调 (47→67→60→52mm)。
#   即: 位置误差的主导量不是可达性, 而是高度/姿态的残余冲突, 与轨迹难度不相关。
# 故采用**稳健基准**: 所有轨迹共用同一套参数, 满足"不要每条轨迹不同参数"。
# 预留扩展点: 后续接入更多大范围数据集, 若出现显著更高压力档, 只需在
# auto_wbc_params 内按 pressure 分档细化即可。
#
# 注意 base_range 必须与 w_base 配套: 标定在 base_range=1.0 下进行。低 w_base 时
# 底盘需更大活动范围才能压精度 (w_base=12 时 base_range 0.15→1.0 使位置 62→52mm);
# 靠 w_bcont=5 的帧间连续性惩罚把底盘步长仍约束在 54mm/帧内, 故放宽不会引入跳变。
#
# 2026-10-20 重标定 (chairbottle, 无效帧插值 + SLAM 段对齐修复后):
#   w_base  位置mean  臂max|Δq|  底盘步长max
#    12     66.9mm    21.8°      54mm
#     6     49.2mm    30.6°     101mm
#     3     34.7mm    23.9°     113mm   <- 最佳平衡 (精度↑近半, 臂跳变与默认相当)
#     1     28.8mm    41.3°     194mm
# 尾段 z≈-0.64 的 ~8 帧为 R1 臂向下物理不可达 (数据边界), 各档均存在, 非参数可解。
# 故稳健基准 w_base 由 12 下调至 3 (精度优先, 臂平滑度几乎不损)。
WBC_PARAMS_ROBUST = {"w_base": 3.0, "w_bcont": 5.0, "base_range": 1.0}


def auto_wbc_params(pressure_p90_mm=None, **overrides):
    """自动选择 WBC 权重 (泛化, 免手工调参): 返回稳健基准, 所有轨迹共用。

    pressure_p90_mm: 可选诊断量 (目标相对跟随底盘到工作空间点云的间隙, mm)。
      当前标定表明其区分度弱, 故不影响返回值; 保留供后续数据分档扩展与日志记录。
    overrides: 显式覆盖 (CLI/配置指定时, 值为 None 的键忽略), 覆盖基准值。
    """
    p = dict(WBC_PARAMS_ROBUST)
    p.update({k: v for k, v in overrides.items() if v is not None})
    p["_pressure_p90_mm"] = pressure_p90_mm
    return p


# ============================================================
# 3b. 全身 IK (WBC): 底盘 + 臂 联合求解 (工业界移动操作主流做法)
# ============================================================
def solve_wbc_track(robot, side, sel, lim, ref_dx, ref_dy, tgt, pad_p,
                    se2_pose, fk_pad, w_pos=10.0, w_ori=10.0,
                    w_base=4.0, w_yaw=3.0, base_range=0.35, yaw_max=0.5,
                    use_yaw=True, n_local=4, n_rand=3, w_cont=1.0, w_bcont=0.4,
                    cont_arm_cap=60.0, base_step_max=0.05, joint_step_max=180.0,
                    w_limit=0.0, limit_margin_deg=12.0, w_posture=0.0,
                    escape_thr=100.0, escape_n=24, max_nfev=150,
                    diff_step=1e-4, seed=0):
    """全身 IK: 每帧把 [底盘 x, y, yaw + 臂 6 关节] 放进**同一个**有界最小二乘。

    动机 (解耦方案的根因): 之前底盘按启发式跟随、臂关节逐帧解耦, 当手转动范围大时
    "末端位置"与"末端姿态"互相冲突 (底盘与手相对位置固定 -> 臂姿态工作空间覆盖不了)。
    把底盘平移(x,y)与 yaw 也当**决策变量**, 底盘就能主动微调到"让目标位姿可达"的位置,
    位置与姿态便可同时压住 —— 这正是移动操作的标准做法 (whole-body control / task-priority IK)。

    正则 (避免底盘乱飞): w_base * (ox, oy) 把底盘拉回「启发式跟随参考」, w_yaw * yaw 抑制转向;
    底盘偏移被限制在 ±base_range 内 (软正则 + 硬边界)。逐帧热启动 + 连续性惩罚保平滑。

    参数 ref_dx/ref_dy: 启发式跟随的底盘偏移 (相对初始底座) —— 作为 WBC 的参考中心。
    返回 (base(N,3)=[dx,dy,yaw], arm(N,6), pos_err(N,)mm, ori_err(N,)deg)。
    """
    from scipy.optimize import least_squares
    N = len(pad_p)
    rng = np.random.default_rng(seed)
    base = np.zeros((N, 3)); arm = np.zeros((N, 6))
    pos_err = np.zeros(N); ori_err = np.zeros(N)

    yl = -yaw_max if use_yaw else 0.0
    yh = yaw_max if use_yaw else 0.0
    lo = np.array([-base_range, -base_range, yl, *lim[:, 0]])
    hi = np.array([base_range, base_range, yh, *lim[:, 1]])
    # 零空间姿态偏好: 限位中点。8 决策量 vs 6 维任务 -> 存在 2 维零空间,
    # 用它把关节拉离限位 (贴限位后只能靠翻分支脱困, 那是 300°+ 的坏动作)。
    q_pref = 0.5 * (lim[:, 0] + lim[:, 1])

    def eval_x(x, k):
        yaw = x[2] if use_yaw else 0.0
        robot.set_root_pose(se2_pose(ref_dx[k] + x[0], ref_dy[k] + x[1], yaw))
        p, R = fk_pad(robot, side, sel, x[3:9])
        p0, R0 = tgt[k]
        pe = float(np.linalg.norm(p - p0)) * 1000.0
        c = (np.trace(R0.T @ R) - 1.0) / 2.0
        oe = float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
        return pe, oe

    def frame_bounds(k, prev):
        """逐帧可行域: 底盘偏移与臂关节都叠加**相邻帧步长硬上界**, 保证不跳。

        为什么必须用硬边界 (软惩罚不够):
          - 底盘: 软惩罚上限 20 时仍出现 307mm 单帧跳 —— 因为数百 mm 的位置误差收益
            远大于惩罚上限, 优化器当然会跳。
          - 臂: 目标本身帧间转向上限仅 14.3°, 但解里出现 j6 +165→-157 (322°)。
            这是**关节角 ±180 表示翻转**: 物理上只差 38°, 但限位 ±165° 不允许穿过
            180°, 于是被迫绕 0 走完 322° —— 对真机是灾难性动作。
          底层手部运动是连续的, 真实所需关节步长远小于 30°/帧, 故硬上界是物理正确的。
          另: 冗余零空间 (底盘2 + 臂6 = 8 自由度 vs 6 维任务) 未被约束时, 解会在
          零空间里游走 (实测 pos_err=0 的帧臂仍动 270°), 硬上界同时抑制这种漂移。
        """
        if prev is None:
            return lo, hi
        blo, bhi = lo.copy(), hi.copy()
        for a in (0, 1):
            blo[a] = max(lo[a], prev[a] - base_step_max)
            bhi[a] = min(hi[a], prev[a] + base_step_max)
        qlo = np.radians(joint_step_max)
        blo[3:9] = np.maximum(lim[:, 0], prev[3:9] - qlo)
        bhi[3:9] = np.minimum(lim[:, 1], prev[3:9] + qlo)
        return blo, bhi

    # 关节限位裕度: 贴近限位时给软惩罚, 避免"贴死限位后只能靠翻分支脱困"。
    q_margin = np.radians(limit_margin_deg)

    def limit_barrier(q):
        below = np.maximum(0.0, (lim[:, 0] + q_margin) - q)
        above = np.maximum(0.0, q - (lim[:, 1] - q_margin))
        return np.concatenate([below, above])

    def solve_best(k, prev):
        """热启动 -> 邻域扰动 -> 全局随机, 三层起点按序试, 取打分最优。

        起点数刻意压小 (n_local=2, n_rand=1): 实测把起点从 11 个降到 4 个,
        精度不变而解算快 2 倍 (51ms/帧 vs 109ms/帧, chairbottle 296 帧);
        真正难逃的坏分支由 solve_escape 兜底, 不靠堆随机起点。
        """
        p0, R0 = tgt[k]
        blo, bhi = frame_bounds(k, prev)
        best, best_s, best_pair = None, 1e18, (1e9, 1e9)

        def _try(s0, nfev):
            nonlocal best, best_s, best_pair

            def resid(x):
                yaw = x[2] if use_yaw else 0.0
                robot.set_root_pose(se2_pose(ref_dx[k] + x[0], ref_dy[k] + x[1], yaw))
                p, R = fk_pad(robot, side, sel, x[3:9])
                parts = [w_pos * (p - p0), w_ori * (R - R0).reshape(-1),
                         w_base * np.array([x[0], x[1]]),
                         w_limit * limit_barrier(x[3:9]),
                         w_posture * (x[3:9] - q_pref)]
                parts.append(np.array([w_yaw * x[2]]) if use_yaw else np.zeros(1))
                return np.concatenate(parts)

            x = least_squares(resid, np.clip(s0, blo + 1e-4, bhi - 1e-4), bounds=(blo, bhi),
                              method="trf", xtol=1e-8, ftol=1e-8, max_nfev=nfev,
                              diff_step=diff_step).x
            pe, oe = eval_x(x, k)
            s = pe + w_ori * oe
            if prev is not None:
                # 臂连续性: 封顶以允许必要时换冗余分支 (不封顶时一次 180° 翻转
                # 罚 540, 会压过 260mm+ 跟踪误差 -> 贴限位, 实测 307mm 误差)。
                cont_arm = w_cont * float(np.degrees(np.abs(x[3:9] - prev[3:9])).max())
                s += min(cont_arm, cont_arm_cap)
            if s < best_s:
                best_s, best, best_pair = s, x, (pe, oe)

        if prev is not None:
            _try(prev, max_nfev)                               # 热启动
            for _ in range(n_local):                           # 邻域扰动
                _try(prev + rng.normal(0, 0.08, 9), max_nfev)
        # 首帧无热启动: 必须给足随机种子与迭代 (只给 1 个起点时实测落到贴限位
        # 坏分支, 误差 1043mm 并连锁触发第二帧 144° 翻转)。仅此一帧, 代价可忽略。
        if prev is None:
            n_r, nfev = max(8, n_rand), max(400, max_nfev)
        else:
            n_r, nfev = n_rand, max_nfev
        for _ in range(n_r):
            _try(np.concatenate([[0.0, 0.0, 0.0], rng.uniform(lim[:, 0], lim[:, 1])]), nfev)
        return best, best_pair

    # 卡死逃逸: 局部解若跟踪仍差 (贴限位/陷入坏分支), 用全局重启重解该帧,
    # 降低连续性权重 (允许换分支), 取跟踪误差最小的解。仅对少数卡死帧触发, 不影响平滑。
    def solve_escape(k, prev):
        p0, R0 = tgt[k]
        blo, bhi = frame_bounds(k, prev)
        best, best_pe = None, 1e18
        for _ in range(escape_n):
            s0 = np.concatenate([rng.uniform(blo[:2], bhi[:2]),
                                 [rng.uniform(blo[2], bhi[2]) if use_yaw else 0.0],
                                 rng.uniform(lim[:, 0], lim[:, 1])])
            def resid_e(x):
                yaw = x[2] if use_yaw else 0.0
                robot.set_root_pose(se2_pose(ref_dx[k] + x[0], ref_dy[k] + x[1], yaw))
                p, R = fk_pad(robot, side, sel, x[3:9])
                parts = [w_pos * (p - p0), w_ori * (R - R0).reshape(-1)]
                parts.append(np.array([w_yaw * x[2]]) if use_yaw else np.zeros(1))
                return np.concatenate(parts)
            x = least_squares(resid_e, np.clip(s0, blo + 1e-4, bhi - 1e-4), bounds=(blo, bhi),
                              method="trf", xtol=1e-8, ftol=1e-8, max_nfev=max_nfev,
                              diff_step=diff_step).x
            pe, oe = eval_x(x, k)
            if pe < best_pe:
                best_pe, best = pe, x
        return best, best_pe

    x0, (pos_err[0], ori_err[0]) = solve_best(0, None)
    base[0] = [ref_dx[0] + x0[0], ref_dy[0] + x0[1], x0[2] if use_yaw else 0.0]
    arm[0] = x0[3:9]
    n_escape = 0
    for k in range(1, N):
        prev = np.concatenate([base[k - 1, :2] - [ref_dx[k - 1], ref_dy[k - 1]],
                               [base[k - 1, 2]], arm[k - 1]])
        xk, (pe_k, oe_k) = solve_best(k, prev)
        if pe_k > escape_thr:
            xe, pe_e = solve_escape(k, prev)
            if pe_e < pe_k * 0.5:      # 明显改善才采纳, 避免误伤
                xk, pe_k = xe, pe_e
                _, oe_k = eval_x(xe, k)
                n_escape += 1
        pos_err[k], ori_err[k] = pe_k, oe_k
        base[k] = [ref_dx[k] + xk[0], ref_dy[k] + xk[1], xk[2] if use_yaw else 0.0]
        arm[k] = xk[3:9]
    if n_escape:
        print(f"    [WBC] 卡死逃逸触发 {n_escape} 帧 (位置误差 > {escape_thr:.0f}mm)")
    return base, arm, pos_err, ori_err


def smooth_wbc_track(robot, side, sel, lim, ref_dx, ref_dy, tgt, pad_p,
                     se2_pose, fk_pad, x_init, w_pos=10.0, w_ori=10.0,
                     w_base=0.2, w_yaw=3.0, w_smooth=6.0, base_range=2.0, yaw_max=0.6,
                     use_yaw=True, sweeps=4, diff_step=1e-4):
    """轨迹级时序优化 (离线 MPC): 在 WBC 初值上做「跟踪 + 平滑」联合优化, 消除逐帧抖动。

    逐帧独立解在冗自由度下会在等价解之间跳变 -> 底盘/关节帧间抖动 (实测底盘 max 730mm/帧)。
    本函数用 Gauss-Seidel 迭代 (每次只更新一帧, 相邻帧固定) 解一个"数据保真 + Laplacian 平滑"问题:

        min_x  Σ_k [ w_pos*||p_k - p0_k||² + w_ori*ori(R_k,R0_k)²        (跟踪)
                     + w_base*||(ox,oy)_k||² + w_yaw*yaw_k²              (正则)
                     + w_smooth*||x_k - mean(x_{k±1})||² ]              (时序平滑)

    每帧仍用有界最小二乘求解 (限位/底盘范围硬约束), 热启动=上一轮该帧解。
    这是 MPC 的离线化: 跟踪项 + 平滑项, 只是时域取整段而非滚动窗口。
    返回 (base(N,3), arm(N,6), pos_err(N,)mm, ori_err(N,)deg)。
    """
    from scipy.optimize import least_squares
    N = len(x_init)
    X = x_init.copy()                       # (N,9) = [ox,oy,yaw,q1..q6]
    yl = -yaw_max if use_yaw else 0.0
    yh = yaw_max if use_yaw else 0.0
    lo = np.array([-base_range, -base_range, yl, *lim[:, 0]])
    hi = np.array([base_range, base_range, yh, *lim[:, 1]])

    def neigh_mean(k):
        js = [j for j in (k - 1, k + 1) if 0 <= j < N]
        return X[js].mean(axis=0)

    for _ in range(sweeps):
        for k in range(N):
            xm = neigh_mean(k)
            p0, R0 = tgt[k]

            def resid(x):
                yaw = x[2] if use_yaw else 0.0
                robot.set_root_pose(se2_pose(ref_dx[k] + x[0], ref_dy[k] + x[1], yaw))
                p, R = fk_pad(robot, side, sel, x[3:9])
                parts = [w_pos * (p - p0), w_ori * (R - R0).reshape(-1),
                         w_base * np.array([x[0], x[1]]),
                         np.array([w_yaw * x[2]]) if use_yaw else np.zeros(1),
                         w_smooth * (x - xm)]
                return np.concatenate(parts)

            X[k] = least_squares(resid, np.clip(X[k], lo + 1e-4, hi - 1e-4), bounds=(lo, hi),
                                 method="trf", xtol=1e-9, ftol=1e-9, max_nfev=120,
                                 diff_step=diff_step).x

    base = np.zeros((N, 3)); arm = np.zeros((N, 6))
    pos_err = np.zeros(N); ori_err = np.zeros(N)
    for k in range(N):
        yaw = X[k, 2] if use_yaw else 0.0
        robot.set_root_pose(se2_pose(ref_dx[k] + X[k, 0], ref_dy[k] + X[k, 1], yaw))
        p, R = fk_pad(robot, side, sel, X[k, 3:9])
        p0, R0 = tgt[k]
        c = (np.trace(R0.T @ R) - 1.0) / 2.0
        pos_err[k] = np.linalg.norm(p - p0) * 1000.0
        ori_err[k] = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        base[k] = [ref_dx[k] + X[k, 0], ref_dy[k] + X[k, 1], yaw]
        arm[k] = X[k, 3:9]
    return base, arm, pos_err, ori_err


def _slerp(Ra, Rb, t=0.5):
    """两旋转矩阵间的球面插值 (四元数 SLERP)。"""
    from scipy.spatial.transform import Rotation as Rot
    qa = Rot.from_matrix(np.asarray(Ra, float)).as_quat()
    qb = Rot.from_matrix(np.asarray(Rb, float)).as_quat()
    if np.dot(qa, qb) < 0:
        qb = -qb
    d = np.clip(np.dot(qa, qb), -1.0, 1.0)
    if d > 0.9995:
        q = qa
    else:
        th = np.arccos(d)
        q = (np.sin((1 - t) * th) * qa + np.sin(t * th) * qb) / np.sin(th)
    return Rot.from_quat(q).as_matrix()


def realign_slam_segments(t_c2w, thr_m=0.12, k_med=12.0):
    """修复 SLAM 世界系的"段不连续"(相机位姿粘滞跳变)。

    现象 (chairbottle 实测): HaWoR 的 SLAM 相机平移在个别帧突跳 (F450 跳 386mm、
    F454 跳 144mm) 且**跳变后保持** -> 世界系整体平移。因手在相机系内平滑, 该跳变
    原样传到手部世界轨迹 -> 目标 teleport -> IK 分支翻转 (视觉"手腕乱跳")。

    做法: 检测相机平移帧间跳变 (> max(thr_m, k_med*中位)), 对跳变帧及之后**累加抵消**
    (段对齐), 使相机轨迹连续。阈值依据: chairbottle 步长中位 8.7mm / p99 52.8mm,
    真跳变 386.9/144.2mm (第三高仅 79mm), 故 >120mm 可干净隔离。

    仅修平移 (实测旋转跳变最大仅 3.3°, 无需处理)。
    返回 (t_c2w_fixed, jumps) —— jumps 为跳变帧索引。
    """
    t = np.array(t_c2w, float, copy=True)
    N = len(t)
    if N < 2:
        return t, []
    dt = np.linalg.norm(np.diff(t, axis=0), axis=1)
    med = float(np.median(dt))
    thr = max(float(thr_m), k_med * med)
    jumps = [i + 1 for i in range(N - 1) if dt[i] > thr]
    orig = t.copy()
    acc = np.zeros(3)
    for j in jumps:
        acc = acc + (orig[j - 1] - orig[j])      # 抵消该跳变
        t[j:] += acc                              # 该帧及之后整体回移 (累加)
    return t, jumps


def clean_pose_sequence(pos, rot, ang_thr=60.0, pos_k=6.0, smooth_win=5):
    """修复目标位姿序列的伪影: ①成块的 ~180° 姿态翻转 ②离群位置跳变。

    实测 (chairbottle): 目标姿态 median 帧间仅 1.6°, 但存在 **成块的 ~175° 翻转**:
        orig101->102: 174.6°   (整块 102..105 停在反向)
        orig105->106: 172.5°   (再翻)    orig109->110: 172.7°  (翻回)
    (原始数据 250fps, 真实运动 <5°/帧, 故 170°+ 的帧间跳变必是上游 SVD 重定向的
    反射/符号歧义伪影。) IK 会忠实跟踪 -> 机械臂分支翻转 -> 视觉上"不平滑"。
    **根因在目标序列, 且是成块出现, 单帧替换会失效 (替换用的邻居本身也是反的)**。

    故采用「增量式时序一致性修复」: 逐帧与**上一帧已修正姿态**比较,
      - 测地角 <= ang_thr: 接受原帧;  - > ang_thr: 判为伪影, **保持上一帧**(块内全被吸收),
    恢复正常后自动接回 (真实渐变运动不受影响, 因其帧间角远小于阈值)。
    位置同理 (阈值 = 中位 + pos_k * MAD)。最后做一次零相位平滑去除台阶。
    返回 (pos_c, rot_c, bad_idx)。
    """
    from scipy.spatial.transform import Rotation as Rot
    pos = np.array(pos, float); rot = np.array(rot, float)
    N = len(rot)

    def geo(a, b):
        c = (np.trace(a.T @ b) - 1.0) / 2.0
        return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))

    held = set()
    rot_c = rot.copy()
    for i in range(1, N):
        if geo(rot_c[i - 1], rot[i]) > ang_thr:
            rot_c[i] = rot_c[i - 1]
            held.add(i)
    # 位置: 检出离群帧后**线性插值**补齐 (不用"保持上一帧"—— 那会级联卡死:
    #   一旦 keep, 之后真实运动使 |pos_c[i-1]-pos[i]| 持续超阈 -> 一路 hold 到结尾,
    #   实测把尾段 141 帧 (含 0.7~1.3m 真实位移) 全冻结)。检测对比**原始**前帧避免级联。
    pos_c = pos.copy()
    dp = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    med = float(np.median(dp)); mad = float(np.median(np.abs(dp - med)))
    thr_p = max(0.08, med + pos_k * mad)
    out = set()
    for i in range(1, N):
        if dp[i - 1] > thr_p:
            out.add(i); out.add(i - 1)
    if out:
        good = np.array([i for i in range(N) if i not in out])
        if len(good) >= 2:
            for j in range(3):
                pos_c[:, j] = np.interp(np.arange(N), good, pos[good, j])
            held |= out

    if smooth_win >= 3 and N > smooth_win:
        padw = smooth_win // 2
        k = np.ones(smooth_win) / smooth_win
        q = Rot.from_matrix(rot_c).as_quat()
        for i in range(1, N):                # 四元数符号对齐, 才能逐分量平滑
            if np.dot(q[i], q[i - 1]) < 0:
                q[i] = -q[i]
        qs = np.stack([np.convolve(np.pad(q[:, j], (padw, padw), mode="reflect"), k, mode="valid")
                       for j in range(4)], axis=1)
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)
        rot_c = Rot.from_quat(qs).as_matrix()
        pos_c = np.stack([np.convolve(np.pad(pos_c[:, j], (padw, padw), mode="reflect"), k, mode="valid")
                          for j in range(3)], axis=1)
    return pos_c, rot_c, sorted(held)


def clip_step(x, max_step):
    """逐帧步长限幅 (在线/离线限速): |x[k]-x[k-1]| 超过 max_step 时沿方向缩到 max_step。

    用于抑制少数离群帧的突然大跳 (如 WBC 底盘 max 442mm/帧), 是工业界 IK 输出后
    常见的 "关节限速 / 底盘限速" 后处理。会引入轻微滞后。
    """
    y = np.array(x, float)
    for k in range(1, len(y)):
        d = y[k] - y[k - 1]
        n = float(np.linalg.norm(d))
        if n > max_step > 0:
            y[k] = y[k - 1] + d * (max_step / n)
    return y


def post_smooth_traj(base_xy, base_yaw, arm, win=11, passes=2,
                     base_step_max=None, arm_step_max=None, smooth_fn=None):
    """输出后处理平滑: 对 (底盘位姿, 臂关节) 轨迹做零相位对称滑动平均, 可选逐帧限速。

    为什么需要这一层: WBC/IK 逐帧独立解在冗余自由度下存在等价解, 会在分支间跳变
    (底盘出现数百 mm/帧的离群帧), 单靠优化里的正则项压不平。工业界标准做法是在
    IK 输出后**再接一层时序滤波 + 限速**。代价: 末端跟踪精度略降 (平滑改变了轨迹)。
    smooth_fn: 传入 rg.smooth_traj (零相位滑动平均) 以复用主管线实现。
    返回 (base_x(N,), base_y(N,), base_yaw(N,), arm(N,6))。
    """
    if smooth_fn is None:
        raise ValueError("需要传入 smooth_fn (零相位滑动平均)")
    bx = smooth_fn(base_xy[:, 0:1], win, passes).ravel()
    by = smooth_fn(base_xy[:, 1:2], win, passes).ravel()
    byaw = smooth_fn(np.asarray(base_yaw, float).reshape(-1, 1), win, passes).ravel()
    arm_s = smooth_fn(arm, win, passes)
    if base_step_max is not None:
        bx = clip_step(bx, base_step_max)
        by = clip_step(by, base_step_max)
        byaw = clip_step(byaw, base_step_max)
    if arm_step_max is not None:
        arm_s = clip_step(arm_s, arm_step_max)
    return bx, by, byaw, arm_s


# ============================================================
# 3c. MANO 三点 -> 夹爪位姿 (对齐上游 compute_analytical_gripper_pose)
# ============================================================
FINGER_BASE_DIST = 0.026906   # 夹爪两指基距 (gripper_config.py)
FINGER_ORIGIN_X = 0.03689     # 指关节在 gripper_link 系的 x (URDF 原值)
GRIP_MAX = 0.05

# 指关节原点/运动轴 (gripper_config.FINGER_GEOM_ARRAYS, 右手)
_FINGER_GEOM = {
    "right": (np.array([FINGER_ORIGIN_X, -0.013453, -0.00012053]),
              np.array([0.0, -1.0, 0.0]),
              np.array([FINGER_ORIGIN_X, 0.013453, 0.00012067]),
              np.array([0.0, 1.0, 0.0])),
    "left": (np.array([FINGER_ORIGIN_X, 0.013453, 0.00012067]),
             np.array([0.0, 1.0, 0.0]),
             np.array([FINGER_ORIGIN_X, -0.013453, -0.00012053]),
             np.array([0.0, -1.0, 0.0])),
}


def mano_gripper_pose(wrist, f1, f2, side="right"):
    """MANO 三点 (腕 j0 / 拇指尖 j4 / 食指尖 j8) -> (夹爪位置, 旋转, 指关节行程)。

    Gram-Schmidt 构造 (与上游一致): X = 腕->指尖中点 (指向), Y = 拇指->食指在 X
    垂面内的分量 (开合), Z = X×Y; 再按夹爪几何的 Y 符号纠正。位置取「指尖中点」
    而非手腕 —— 两指指尖与 MANO 指尖重合, gripper_link 落在指尖后方 37mm。
    """
    o1, a1, o2, a2 = _FINGER_GEOM[side]
    wrist = np.asarray(wrist, float)
    midpoint = (np.asarray(f1, float) + np.asarray(f2, float)) / 2

    v_pointing = midpoint - wrist
    X = v_pointing / max(np.linalg.norm(v_pointing), 1e-9)

    v_open = np.asarray(f2, float) - np.asarray(f1, float)
    v_open_proj = v_open - np.dot(v_open, X) * X
    Y = v_open_proj / max(np.linalg.norm(v_open_proj), 1e-9)
    Z = np.cross(X, Y)

    if np.sign((o2 - o1)[1]) * np.dot(Y, v_open) < 0:      # 开合轴与夹爪几何一致
        Y, Z = -Y, -Z
    R = np.column_stack([X, Y, Z])
    if np.linalg.det(R) < 0:
        R = np.column_stack([X, -Y, -Z])

    finger_dist = float(np.linalg.norm(v_open))
    jv = max(0.0, min(GRIP_MAX, (finger_dist - FINGER_BASE_DIST) / 2))
    mid_in = ((o1 + a1 * jv) + (o2 + a2 * jv)) / 2
    return midpoint - R @ mid_in, R, jv


# ============================================================
# 4. 可视化: 地面路径标记 (起点红 + 沿轨迹灰) + 手部目标路径
# ============================================================
def add_path_markers(scene, create_box, base_xy, start_xy, n_marks=40):
    create_box(scene, sapien.Pose(p=[start_xy[0], start_xy[1], 0.006]),
               half_size=[0.06, 0.06, 0.006], color=(1, 0, 0), name="base_start", is_static=True)
    step = max(1, len(base_xy) // n_marks)
    for kk in range(0, len(base_xy), step):
        create_box(scene, sapien.Pose(p=[base_xy[kk, 0], base_xy[kk, 1], 0.004]),
                   half_size=[0.02, 0.02, 0.004], color=(0.1, 0.1, 0.1),
                   name=f"base_path_{kk}", is_static=True)


class TargetMarker:
    """手部目标可视化: 每帧把一个醒目小球移动到当前目标位置, 并在地面留下目标路径。

    使"底盘/机械臂是否跟上了手"一眼可见 (否则画面里没有参照物)。
    """

    def __init__(self, scene, pad_p, make_box, color=(1.0, 0.2, 0.2), r=0.03):
        mat = sapien.render.RenderMaterial(base_color=[*color, 1.0])
        builder = scene.create_actor_builder()
        builder.add_sphere_visual(radius=r, material=mat)
        self.actor = builder.build_kinematic(name="hand_target")
        # 目标水平投影的地面路径 (淡蓝小点)
        step = max(1, len(pad_p) // 40)
        for kk in range(0, len(pad_p), step):
            make_box(scene, sapien.Pose(p=[pad_p[kk, 0], pad_p[kk, 1], 0.003]),
                     half_size=[0.015, 0.015, 0.003], color=(0.2, 0.4, 1.0),
                     name=f"tgt_path_{kk}", is_static=True)

    def update(self, p):
        self.actor.set_pose(sapien.Pose(p=[p[0], p[1], p[2]]))


# ============================================================
# 5. 相机: 固定机位自动布置 (按路径包围盒)
# ============================================================
def auto_cameras(scene, look_at_pose, base_xy, pad_p, W=480, H=360, fovy=50):
    """按路径包围盒自动布置固定机位 (正面/侧面/俯视), 覆盖整条轨迹。

    返回 (cams, ctr): cams 顺序 [front, side, top]; ctr 为路径中心 (供跟随视角用)。
    """
    xy = np.concatenate([base_xy, pad_p[:, :2]], axis=0)
    lo, hi = xy.min(0), xy.max(0)
    ctr = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]),
                    0.5 * (pad_p[:, 2].min() + pad_p[:, 2].max())])
    span = max(hi[0] - lo[0], hi[1] - lo[1], 1.0)
    d = 1.15 * span + 0.8 * (pad_p[:, 2].max() - pad_p[:, 2].min()) + 1.5
    fv = np.deg2rad(fovy)
    mk = lambda nm: scene.add_camera(name=nm, width=W, height=H, fovy=fv, near=0.05, far=500)
    front = mk("front"); front.entity.set_pose(look_at_pose(ctr + [0, d, 0.5 * d], ctr))
    side = mk("side"); side.entity.set_pose(look_at_pose(ctr + [-d, 0, 0.5 * d], ctr))
    top = mk("top"); top.entity.set_pose(look_at_pose(ctr + [0, 0, 1.4 * d], ctr))
    return [front, side, top], ctr


def fpv_cam_pose(base_xy, forward, head_z, look_at, fwd_off=0.12):
    """机器人第一视角 (机载 FPV): 相机在躯干顶端前方, 视线朝向当前手部目标。

    让手/夹爪始终居于画面中心 —— 否则固定朝前看时, 手偏移就看不到 (画面全白)。
    forward 为机器人前向 (由工作空间推导); look_at 传入当前帧手部目标 (世界系)。
    """
    b = np.asarray(base_xy, np.float64)
    f = np.asarray(forward, np.float64)
    eye = [b[0] + f[0] * fwd_off, b[1] + f[1] * fwd_off, float(head_z)]
    return eye, [float(look_at[0]), float(look_at[1]), float(look_at[2])]
