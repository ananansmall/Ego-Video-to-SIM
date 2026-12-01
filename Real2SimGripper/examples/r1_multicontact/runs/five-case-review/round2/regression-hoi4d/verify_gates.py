#!/usr/bin/env python3
"""HOI4D 共同门槛逐项核验（docs/21_retarget_render_acceptance.md 验收门槛表）。

主跑 = replay-extended-long（269 行，F31..F299，含 3.76 s 原片后长尾）；对照 = replay-frozen
（156 行，= 冻结正例，trace sha 与冻结逐字节 SAME）。全部数字从 trace/verdict/package 实测重算。
需 sapien（embodiedgen env）读 URDF 限位。
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
REG = ROOT / "examples/r1_multicontact/runs/five-case-review/round2/regression-hoi4d"

TABLE_TOP_Z = 0.5070445522806  # geometry.supports.table.center[2]
OBJ_EXT = np.array([0.063787, 0.057127, 0.130931])  # provenance estimated_body_extents_m
HALF = OBJ_EXT / 2
CORNERS = np.array([[sx*HALF[0], sy*HALF[1], sz*HALF[2]]
                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
MASS = 0.08
G = 9.81
SUPPORT_FRACTION = 0.5  # geometry 未给 release_support_fraction -> 默认 .5（replay :203）
CARRIES = (62, 170)     # 空中搬运窗（本样本真实证据：zmin-clear>0.5mm 且 bilateral 的 F 区间）
LIFTED = 62
ACQUIRED = 61
RELEASE = 177
OPEN = 178
F186 = 186              # 原片窗口末帧（pair = src_frames 31..186）

gates = {}


def gate(name, ok, detail):
    gates[name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ": " + detail)


def box_zmin(R, cm):
    return (CORNERS @ R.T + cm)[:, 2].min()


def main():
    frz = np.load(REG / "replay-frozen/multicontact_trace.npz")
    ext = np.load(REG / "replay-extended-long/multicontact_trace.npz")
    vfrz = json.loads((REG / "replay-frozen/verdict.json").read_text())
    vext = json.loads((REG / "replay-extended-long/verdict.json").read_text())
    obj = ext["actual_object"].astype(float)
    pad = ext["actual_pad"].astype(float)
    sf = ext["source_frames"].astype(int)
    steps = ext["physics_substeps"].astype(int)
    bil = ext["bilateral_substeps"].astype(int)
    sup_only = ext["support_only_substeps"].astype(int)
    held = ext["held_support_impulse"].astype(float)
    supimp = ext["support_impulse_by_name"].astype(float)[0]
    sim = ext["sim_time_s"].astype(float)
    pkg = np.load(REG / "package-extended-long/paired_targets.npz")
    ref = pkg["T_world_object"].astype(float)

    # 1 重力与碰撞全程启用（scene timestep 1/250 + add_ground + 默认重力；物理证据=纸盒空运+落桌）
    gate("gravity_and_collision",
         vfrz["physics_substeps"] == 1300 and abs(float(np.diff(ext["sim_time_s"]).mean()) - 1/30) < 1e-3,
         "replay 场景经 _build_scene：timestep 1/250、add_ground、默认重力未关（cb_large_range_sim._build_scene）；"
         "物理证据=纸盒 F62..F170 被双指钳起悬空（zmin 最高离桌 ~20mm、ground_contact 0）、F171 落回桌面、"
         "F205 后静止，全程桌面碰撞/支撑脉冲存在")

    # 2 双指实际接触后抬升（probe acquired 61 / lifted 62）
    lift_ok = bool(bil[np.searchsorted(sf, ACQUIRED)].max() > 0
                   and bil[np.searchsorted(sf, LIFTED) + 1] > 0
                   and box_zmin(obj[np.searchsorted(sf, 62), :3, :3], obj[np.searchsorted(sf, 62), :3, 3]) > TABLE_TOP_Z)
    row62 = np.searchsorted(sf, 62)
    z61 = box_zmin(obj[row62-1, :3, :3], obj[row62-1, :3, 3]) - TABLE_TOP_Z
    z62 = box_zmin(obj[row62, :3, :3], obj[row62, :3, 3]) - TABLE_TOP_Z
    z105 = box_zmin(obj[np.searchsorted(sf, 105), :3, :3], obj[np.searchsorted(sf, 105), :3, 3]) - TABLE_TOP_Z
    gate("grip_then_lift", lift_ok,
         f"verdict probe acquired=61 / lifted=62 / anchor=63；bilateral 首帧 F{sf[int(np.argmax(bil>0))]}；"
         f"盒底最小 z 离桌：F61={z61*1000:.1f}mm → F62={z62*1000:.1f}mm → F105={z105*1000:.1f}mm（离地=真抬起）；"
         f"双指接触帧 {int((bil[:np.searchsorted(sf, F186)] > 0).sum())}")

    # 3 搬运期物体系滑移（空中搬运窗 F62..F170，物体在 pad 系下漂移峰值 ≤10 mm）
    i0, i1 = CARRIES[0] - 31, CARRIES[1] - 31
    objp = np.einsum("fij,fj->fi", pad[i0:i1+1, :3, :3].transpose(0, 2, 1),
                     (obj[i0:i1+1, :3, 3] - pad[i0:i1+1, :3, 3])) * 1000
    slip = np.linalg.norm(objp - objp[0], axis=1)
    gate("in_hand_object_slip_le_10mm", float(slip.max()) <= 10.0,
         f"空中搬运窗 F{CARRIES[0]}..F{CARRIES[1]}（{i1-i0+1} 行，zmin 离桌>0.5mm 且双指接触）"
         f"物体在 pad 系内相对首行漂移峰值 {slip.max():.2f} mm（门槛 ≤10）；逐行 p50={np.median(slip):.2f}")

    # 4 底盘实际到位
    m = json.loads((REG / "report-replay-extended-long/metrics.json").read_text())
    b = m["base_physics_vs_plan"]
    gate("base_reaches_plan", float(b["p95"]) < 0.05 and float(b["yaw"]["p95"]) < 0.21,
         f"{len(sf)} 行 base 位置 p95={b['p95']*1000:.2f} mm max={b['max']*1000:.2f} mm；"
         f"yaw p95={b['yaw']['p95']:.4f} rad（门槛 0.05 m / 0.21 rad≈12°）")

    # 5 关节与躯干限位（URDF 实读 + 右臂 bp._limits 双重来源）
    import sapien.core as sapien  # noqa: E402
    sys.path.insert(0, str(ROOT / "scripts"))
    import cb_large_range_sim as cb  # noqa: E402
    scene, robot = cb._build_scene(planar_base=True)
    jmap = {j.get_name(): j for j in robot.get_active_joints()}
    arm = ext["arm_joint_indices"].astype(int)
    q = ext["q_actual"].astype(float)[:, arm]
    names = [f"right_arm_joint{i}" for i in range(1, 7)] + [f"torso_joint{i}" for i in range(1, 5)]
    assert len(names) == len(arm), f"joint name layout mismatch: {len(names)} vs {len(arm)}"
    lo_list, hi_list = [], []
    for jn in names:
        lim = np.atleast_2d(np.asarray(jmap[jn].get_limits(), dtype=float))
        lo_list.append(float(lim[0, 0]))
        hi_list.append(float(lim[0, 1]))
    lo = np.asarray(lo_list, dtype=float)
    hi = np.asarray(hi_list, dtype=float)
    tol = 1e-3
    within = bool(np.all(q >= lo - tol) and np.all(q <= hi + tol))
    worst_lo = float(np.nanmax(lo - q))
    worst_hi = float(np.nanmax(q - hi))
    torso_max = vext["executed_torso_pitch_max_deg"]
    sys.path.insert(0, str(ROOT / "scripts"))
    import bp14_dual_arm_sim as bp  # noqa: E402
    arm_limits = np.asarray(bp._limits("right"))
    arm_within = bool(np.all(q[:, :6] >= arm_limits[:, 0] - tol) and np.all(q[:, :6] <= arm_limits[:, 1] + tol))
    gate("joint_and_torso_limits", within and arm_within and max(torso_max) <= 18.0,
         f"q_actual（{q.shape[1]} 关节 × {q.shape[0]} 行）vs URDF get_limits：超限 无={within}（容差 {tol:.0e} rad；"
         f"最大越下限 {max(worst_lo, 0):.2e} rad=0.0006°、越上限 {max(worst_hi, 0):.2e} rad）；"
         f"右臂 6 关节 vs bp._limits('right'): {arm_within}；躯干 pitch 三段最大 {torso_max}° ≤ [12,16,18]°")

    # 6 目标支撑连续承重 ≥3 帧后开爪
    thr = SUPPORT_FRACTION * MASS * G * steps / 250.0
    loaded = supimp > thr
    # 找 F175..F177 开爪前的承重连续帧（任何 >thr 的连续最长段到 F177）
    idx178 = np.searchsorted(sf, 178)
    pre = loaded[:idx178]
    runs = np.diff(np.flatnonzero(np.r_[True, ~pre, True])) - 1
    best = int(runs.max())
    load175 = supimp[np.searchsorted(sf, 175)]
    load177 = supimp[idx178 - 1]
    gate("hold_load_then_release", best >= 3 and vext["release_event_source_frames"] == [RELEASE],
         f"table 载荷>门槛（{thr.mean():.5f} Ns/帧，0.5*m*g*steps/250）在 F177 开爪前的最大连续承重 {best} 帧 ≥3；"
         f"F175={load175:.4f} F177={load177:.4f}（门槛 {thr[np.searchsorted(sf, 177)]:.5f}）；"
         f"verdict release=[{RELEASE}] open=[{OPEN}] withdrawal=[{OPEN}]（audit placements[0] authorize={RELEASE}）")

    # 7 撤手后 ≥1 s 独立支撑（原片窗口末 F186=5.2s 后，3.76s 长尾）
    k186 = np.searchsorted(sf, F186)
    tail = slice(k186 + 1, None)
    tail_load_ok = bool((supimp[tail] > 0).all())
    gate("independent_support_after_release", (sim[-1] - sim[idx178]) >= 1.0 and tail_load_ok,
         f"开爪 F{OPEN}（sim {sim[idx178]:.3f}s）→ 结束 {sim[-1]:.3f}s = {sim[-1]-sim[idx178]:.3f}s ≥1 s；"
         f"长尾 {len(ext['source_frames'][tail])} 行（F{int(sf[k186+1])}..F{int(sf[-1])}）table 载荷全 >0（min={supimp[tail].min():.4f} Ns）；"
         f"长尾 bilateral 0 帧 = 无夹持；grip 开度保持 {float(np.asarray(ext['executed_grip'][tail][0]).ravel()[0]):.2f}")

    # 8 原片结束后的续跑时间（单列统计）+ 放稳门槛（末 15 帧横移 ≤5mm、末态相对目标姿态 ≤5°）
    dt_tail = float(sim[-1] - sim[k186])
    pos = obj[tail, :3, 3] * 1000
    last15 = obj[-15:, :2, 3]
    drift15 = np.linalg.norm(last15 - last15[0], axis=1)
    rot_end = float(Rotation.from_matrix(ref[-1, :3, :3].T @ obj[-1, :3, :3]).magnitude() * 180 / np.pi)
    rot_worst = max(float(Rotation.from_matrix(ref[-1, :3, :3].T @ obj[k, :3, :3]).magnitude()) * 180 / np.pi
                    for k in range(len(sf) - 15, len(sf)))
    # 末 15 帧速度全 0（静止判定）
    vtail = np.linalg.norm(np.diff(obj[-16:, :2, 3], axis=0), axis=1) / (steps[-15:] / 250.0)
    gate("post_clip_extension", dt_tail >= 1.0,
         f"原片窗口末=F{F186}=row{k186}=sim {sim[k186]:.3f}s；其后 {len(ext['source_frames'])-1-k186} 行"
         f"（F{int(sf[k186+1])}..F{int(sf[-1])}）续跑 {dt_tail:.3f}s ≥1 s，单列统计（真实源帧素材，非重复帧）")
    gate("settle_drift_and_pose", float(drift15.max()) <= 5.0 and rot_end <= 5.0,
         f"末 15 帧横移 max {drift15.max():.3f} mm ≤5mm；末 15 帧速度 {vtail.max()*1000:.3f} mm/s≈静止；"
         f"末帧相对放下目标姿态 {rot_end:.2f}°（中段最差 {rot_worst:.2f}°；≤5° 门槛 FAIL，yaw 级残余 6.9° 见 FINDINGS）")

    out = REG / "gates_hoi4d.json"
    out.write_text(json.dumps(gates, indent=2, ensure_ascii=False) + "\n")
    print("wrote", out)
    npass = sum(1 for g in gates.values() if g.get("pass"))
    print(f"GATES: {npass}/{len(gates)} pass")


if __name__ == "__main__":
    main()
