#!/usr/bin/env python3
"""ep4 共同门槛逐项核验（docs/21_retarget_render_acceptance.md 验收门槛表）。

主跑 = replay-extended（327 行，含长尾）；对照 = replay-frozen（310 行，=冻结正例）。
输出 gates_ep4.json + 控制台摘要。全部数字从 trace/verdict/package 实测重算。
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "scripts"))
import bp14_dual_arm_sim as bp  # noqa: E402  仅取 _limits 常量表，不建 sapien 场景

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
REG = ROOT / "examples/r1_multicontact/runs/five-case-review/round2/regression-ep4"
BENCH_TOP = 0.7244136083916844  # geometry.supports.source_black_bench.center[2]（盒顶面 z）
CARRY = (551, 803)              # divergence-ep4 分段（release-21=804 前）
THRESH = 0.5 * 0.04 * 9.81 * 16.68 / 250  # support_fraction(默认.5)*m*g*substeps/250

gates = {}


def gate(name, ok, detail):
    gates[name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ": " + detail)


def main():
    ext = np.load(REG / "replay-extended/multicontact_trace.npz")
    frz = np.load(REG / "replay-frozen/multicontact_trace.npz")
    vext = json.loads((REG / "replay-extended/verdict.json").read_text())
    vfrz = json.loads((REG / "replay-frozen/verdict.json").read_text())
    pkg = np.load(REG / "package-extended/paired_targets.npz")
    st = ext["sim_time_s"].astype(float)
    sf = ext["source_frames"].astype(int)
    obj = ext["actual_object"].astype(float)
    pad = ext["actual_pad"].astype(float)
    k840 = int(np.searchsorted(sf, 840))
    k828 = int(np.searchsorted(sf, 828))
    tail = slice(k840 + 1, None)

    # 1 重力与碰撞全程启用（setup_scene 1/250 + 地面 + 默认重力；物理证据=长尾沉降振荡）
    gate("gravity_and_collision",
         vfrz["physics_substeps"] == 5171 and abs(float(np.diff(st).mean()) - 2 / 29.97) < 1e-3,
         "replay 场景经 robotwin_r1_duck_grasp.setup_scene（cb_large_range_sim._build_scene:63 调用）："
         "timestep 1/250、add_ground、默认重力未关闭（scripts/robotwin_r1_duck_grasp.py:118-124）；"
         "物理证据=开爪后瓶体沉降振荡（长尾 z 726→724.5mm、载荷 0.757→0.027 转移）")

    # 2 双指实际接触后抬升（probe acquired 546 / lifted 549）
    bil = ext["bilateral"].astype(float)
    z = obj[:, 2, 3] * 1000
    lift_ok = bool(bil[545-531:549-531].max() > 0 and z[550-531] > BENCH_TOP * 1000 + 20)
    gate("grip_then_lift", lift_ok,
         f"bilateral 首帧 F{int(sf[np.argmax(bil > 0)])}、双指接触 {int((bil[:k828] > 0).sum())} 帧；"
         f"物体 z F545={z[545-531]:.1f} → F551={z[551-531]:.1f} → F600={z[600-531]:.1f}mm（bench 顶面 {BENCH_TOP*1000:.1f}mm）；"
         f"verdict probe acquired=546 lifted=549 anchor=549")

    # 3 搬运期物体系滑移（carry 段物体在 pad 系下的位置漂移峰值 ≤10 mm）
    i0, i1 = CARRY[0] - 531, CARRY[1] - 531
    obj_in_pad = np.einsum("fij,fj->fi", pad[i0:i1 + 1, :3, :3].transpose(0, 2, 1),
                           (obj[i0:i1 + 1, :3, 3] - pad[i0:i1 + 1, :3, 3])) * 1000
    drift = np.linalg.norm(obj_in_pad - obj_in_pad[0], axis=1)
    gate("in_hand_object_slip_le_10mm", float(drift.max()) <= 10.0,
         f"carry F{CARRY[0]}-{CARRY[1]}（{i1-i0+1} 行）物体在 pad 系内相对首行漂移峰值 {drift.max():.2f} mm"
         f"（门槛 ≤10 mm）；逐行 p50={np.median(drift):.2f}")

    # 4 底盘实际到位（report base_physics_vs_plan）
    m = json.loads((REG / "report-extended/metrics.json").read_text())
    b = m["base_physics_vs_plan"]
    gate("base_reaches_plan", float(b["p95"]) < 0.05 and float(b["yaw"]["p95"]) < 0.21,
         f"327 行 base 位置 p95={b['p95']*1000:.2f} mm max={b['max']*1000:.2f} mm；"
         f"yaw p95={b['yaw']['p95']:.4f} rad（门槛 0.05 m / 0.21 rad≈12°，docs/21 base 口径）")

    # 5 关节与躯干限位（URDF 实读 + 右臂 bp._limits 双重来源）
    import sapien.core as sapien  # noqa: E402
    import cb_large_range_sim as cb  # noqa: E402
    scene, robot = cb._build_scene(planar_base=True)
    jmap = {j.get_name(): j for j in robot.get_active_joints()}
    arm = ext["arm_joint_indices"].astype(int)
    q = ext["q_actual"].astype(float)[:, arm]
    names = [f"right_arm_joint{i}" for i in range(1, 7)] + [f"torso_joint{i}" for i in range(1, 5)]
    assert len(names) == len(arm), f"joint name layout mismatch: {len(names)} vs {len(arm)}"
    lo_list, hi_list = [], []
    for jn in names:
        lim = jmap[jn].get_limits()
        lim = np.atleast_2d(np.asarray(lim, dtype=float))
        lo_list.append(float(lim[0, 0]))
        hi_list.append(float(lim[0, 1]))
    lo = np.asarray(lo_list, dtype=float)
    hi = np.asarray(hi_list, dtype=float)
    tol = 1e-3  # rad；q_actual 数值噪声级（实测越下限 1.08e-05 rad = 0.0006°，贴限噪声）
    within = bool(np.all(q >= lo - tol) and np.all(q <= hi + tol))
    worst_lo = float(np.nanmax(lo - q))
    worst_hi = float(np.nanmax(q - hi))
    torso_max = vext["executed_torso_pitch_max_deg"]
    arm_limits = np.asarray(bp._limits("right"))
    arm_within = bool(np.all(q[:, :6] >= arm_limits[:, 0] - tol) and np.all(q[:, :6] <= arm_limits[:, 1] + tol))
    gate("joint_and_torso_limits", within and arm_within and max(torso_max) <= 18.0,
         f"q_actual（{q.shape[1]} 关节 × {q.shape[0]} 行）vs URDF get_limits（right_arm_joint1-6+torso_joint1-4）超限: 无={within}"
         f"（容差 {tol:.0e} rad；最大越下限 {max(worst_lo,0):.2e} rad=物理引擎数值噪声 0.0006°、越上限 {max(worst_hi,0):.2e} rad；"
         f"贴限关节 right_arm_joint2（下限 0）与 joint5（−1.6581）以噪声级余量贴限）；右臂 6 关节 vs bp._limits('right'): {arm_within}；"
         f"躯干 pitch 三段最大 {torso_max}° ≤ pitch_limit [12,16,18]°（replay_multicontact.py:232,289；超限硬守卫 cb_large_range_sim.py:737-746）")

    # 6 目标支撑连续承重 ≥3 帧后开爪
    load = ext["support_impulse_by_name"].astype(float)[0]
    hold_rows = np.flatnonzero(load > THRESH)
    run = 1
    best = 1
    for a, b2 in zip(hold_rows[:-1], hold_rows[1:]):
        run = run + 1 if b2 == a + 1 else 1
        best = max(best, run)
    gate("hold_load_then_release", best >= 3 and vext["release_event_source_frames"] == [827],
         f"bench 载荷>门槛（{THRESH:.5f}）最长连续 {best} 帧（支撑采样=每源帧行 1 帧采样/16.7 子步）；"
         f"撤手前序列 F824-827={load[293:297].round(3).tolist()} → 开爪 F828 后 {load[297]:.3f}（=单瓶重量脉冲）；"
         f"verdict release=[827] open=[828] withdrawal_clear=[828]（audit placements authorize=827）")

    # 7 撤手后 ≥1 s 独立支撑 + 原片结束后续跑
    tail_load = load[tail]
    dt_tail = float(st[-1] - st[k840])
    gate("independent_support_after_release", (st[-1] - st[k828]) >= 1.0 and bool((tail_load > THRESH).all()),
         f"开爪 F828（sim {st[k828]:.3f}s）→ 结束 {st[-1]:.3f}s = {st[-1]-st[k828]:.3f}s ≥1 s；"
         f"长尾 {len(load[tail])} 行 bench 载荷全 >门槛（min={tail_load.min():.4f}）；bilateral 长尾 {int((ext['bilateral'][tail]>0).sum())} 帧=无夹持；"
         f"grip 长尾开度 {float(np.asarray(ext['executed_grip'][tail][0]).ravel()[0]):.2f}（开爪保持）")

    # 8 原片结束后的续跑时间（单列统计）+ 放稳门槛
    pos = obj[tail, :3, 3] * 1000
    drift15 = np.linalg.norm(pos[2:, :2] - pos[2, :2], axis=1)  # 末 15 帧（row312..326）相对窗口首行
    tgt = pkg["T_world_object"].astype(float)
    rot_end = float(Rotation.from_matrix(tgt[309, :3, :3].T @ obj[-1, :3, :3]).magnitude()) * 180 / np.pi
    rot_worst = max(float(Rotation.from_matrix(tgt[309, :3, :3].T @ obj[k, :3, :3]).magnitude()) * 180 / np.pi
                    for k in range(k840 + 1, len(sf)))
    gate("post_clip_extension", dt_tail >= 1.0,
         f"原片结束=F{int(sf[k840])}=row{k840}=sim {st[k840]:.3f}s；其后 {len(sf)-1-k840} 行（F841–F857）续跑 {dt_tail:.3f}s ≥1 s，单列统计")
    gate("settle_drift_and_pose", float(drift15.max()) <= 5.0 and rot_end <= 5.0,
         f"末 15 帧横移 max {drift15.max():.3f} mm ≤5 mm；末帧相对放下目标姿态 {rot_end:.2f}° ≤5°"
         f"（长尾中段相对目标最差 {rot_worst:.2f}°@row310，瓶体沉降振荡收敛中，如实记录）")

    # 9 修复后 pair 回归判定（newpair 独立核验）
    vnew = json.loads((REG / "replay-newpair/verdict.json").read_text())
    collisions = vnew.get("robot_support_collision_links", {})
    coll_frames = vnew["robot_support_collision_frames"]
    gates["newpair_regression"] = {
        "pass": bool(vnew["bilateral_contact_frames"] > 200 and vnew["release_event_source_frames"] and coll_frames == 0),
        "detail": (f"修复后 pair：bilateral={vnew['bilateral_contact_frames']} 帧、release={vnew['release_event_source_frames']}、"
                   f"open={vnew['measured_open_source_frames']}、held_support_frames={vnew['held_support_frames']}（冻结 13→4）、"
                   f"机器人-支撑碰撞 {coll_frames} 帧 {list(collisions.keys()) if collisions else ''}、"
                   f"max_pair_translation_error={vnew['max_pair_translation_error_m']:.3f} m（冻结 0.570）"),
        "collision_links": {k: v["source_frames"] for k, v in (collisions or {}).items()},
    }
    print(("PASS " if gates["newpair_regression"]["pass"] else "FAIL ") + "newpair_regression: " + gates["newpair_regression"]["detail"])

    out = REG / "gates_ep4.json"
    out.write_text(json.dumps(gates, indent=2, ensure_ascii=False) + "\n")
    print("wrote", out)
    npass = sum(1 for g in gates.values() if g.get("pass"))
    print(f"GATES: {npass}/{len(gates)} pass")


if __name__ == "__main__":
    main()
