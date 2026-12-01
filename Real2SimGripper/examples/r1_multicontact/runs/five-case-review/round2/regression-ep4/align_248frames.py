#!/usr/bin/env python3
"""ep4 优先问题：右手有效观测的 248 帧上，原手、Stage 0、命令与实测（修复后）从哪里开始分开？

四层定义（全部 T_world_pad，米制世界，同一工具定义）：
  原手 raw     = tracking/source_right_wrist_ras_metric.npz 的 T_world_pad_retarget
                 （EF3R 度量手 svd + PAD_FWD 工具偏置，观测帧散点 518..850）
  Stage 0 st0  = divergence-ep4/preserved_stage0_tmp/stage0_trace.npz 的 T_world_pad
                 （field_map 直映射 ≡ 旧 package pair，脚本内重新验证恒等）
  命令 cmd     = replay-newpair/multicontact_trace.npz 的 commanded_pad（修复后物理下发）
  实测 act     = replay-newpair/multicontact_trace.npz 的 actual_pad（修复后物理实测）

对齐基准：旧 package paired_targets.npz 的 source_wrist_observed==True 的 248 帧
（src_frames 531..840 连续；tracking 帧散点按帧号映射）。

分离对（逐帧位置 mm / SO(3) 角度 deg）：
  A raw-vs-st0（观测层→写入层）      B st0-vs-newpair（写入层修复位移）
  C newpair-vs-cmd（pair→下发命令）  D cmd-vs-act（下发→实测）
  E raw-vs-act（原手→修复后实测总分离）  F cmd-vs-act 冻结物理对照（replay-frozen）

首分离帧口径：位置 >5 mm 或角度 >2°（divergence-456/ep4 逐帧口径）；另报 docs/21
单帧 50 mm / 12° 门槛首帧。分段沿用 divergence-ep4：pick_anchor=545、release=825。
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
R2 = ROOT / "examples/r1_multicontact/runs/five-case-review/round2"
REG = R2 / "regression-ep4"
RUN = ROOT / "examples/egoexplore/ep4/runs/source-small-flask-20261117"

PICK_ANCHOR = 545
RELEASE = 825


def seg_of(f):
    if f < PICK_ANCHOR:
        return "prepick"
    if f <= PICK_ANCHOR + 5:
        return "pick_blend"
    if f < RELEASE - 21:
        return "carry"
    if f <= RELEASE + 3:
        return "release_blend"
    return "withdraw"


def pdiff(Ta, Tb):
    dp = np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) * 1000.0
    da = float(Rotation.from_matrix(Ta[:3, :3].T @ Tb[:3, :3]).magnitude()) * 180.0 / np.pi
    return dp, da


def stats(d, kind="mm"):
    if len(d) == 0:
        return "n=0"
    q = np.quantile(d, [0.5, 0.95])
    return f"n={len(d)} p50={np.median(d):.1f} p95={q[1]:.1f} max={d.max():.1f} {kind}"


def main():
    T = np.load(RUN / "tracking/source_right_wrist_ras_metric.npz")
    S = np.load(R2 / "divergence-ep4/preserved_stage0_tmp/stage0_trace.npz")
    P_old = np.load(ROOT / "examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package/paired_targets.npz")
    P_new = np.load(REG / "package-newpair/paired_targets.npz")
    Tr_new = np.load(REG / "replay-newpair/multicontact_trace.npz")
    Tr_ext = np.load(REG / "replay-extended/multicontact_trace.npz")
    Tr_frz = np.load(REG / "replay-frozen/multicontact_trace.npz")

    fr_p = P_old["src_frames"].astype(int)
    fr_t = T["source_frames"].astype(int)
    obs = P_old["source_wrist_observed"].astype(bool)
    obs_new = P_new["source_wrist_observed"].astype(bool)
    st0 = S["T_world_pad"].astype(float)
    sf_st0 = S["src_frames"].astype(int)
    assert np.array_equal(sf_st0, fr_p), "stage0 frames mismatch"
    i_of = {f: i for i, f in enumerate(fr_t)}
    raw_ret = T["T_world_pad_retarget"].astype(float)

    # Stage0 ≡ 旧 pair 恒等复验
    d_sp = np.abs(st0 - P_old["T_world_pad"].astype(float)).max()
    print(f"[guard] max|Stage0 - old pair T_world_pad| = {d_sp:.3e}  (直映射恒等复验)")
    # 新 pair 帧基与 observed mask 一致性
    assert np.array_equal(P_new["src_frames"].astype(int), fr_p), "new pair frames mismatch"
    print(f"[guard] observed mask old vs new pair equal: {np.array_equal(obs, obs_new)}; "
          f"observed={obs.sum()} (期待 248)")
    assert int(obs.sum()) == 248, f"observed rows = {obs.sum()} != 248"

    rows = []
    for i, f in enumerate(fr_p):
        if not obs[i]:
            continue
        j = i_of.get(f)
        k = i  # package/stage0/trace 帧与 fr_p 同序（连续 531..840）
        raw = raw_ret[j] if j is not None and np.isfinite(raw_ret[j]).all() else None
        newp = P_new["T_world_pad"].astype(float)[k]
        st0i = st0[k]
        cmd = Tr_new["commanded_pad"].astype(float)[k]
        act = Tr_new["actual_pad"].astype(float)[k]
        cmd_f = Tr_frz["commanded_pad"].astype(float)[k]
        act_f = Tr_frz["actual_pad"].astype(float)[k]
        r = dict(frame=int(f), seg=seg_of(f), raw_finite=raw is not None)
        pairs = {}
        if raw is not None:
            pairs["A_raw_vs_st0"] = pdiff(raw, st0i)
            pairs["B_st0_vs_newpair"] = pdiff(st0i, newp)
            pairs["E_raw_vs_act"] = pdiff(raw, act)
        pairs["C_newpair_vs_cmd"] = pdiff(newp, cmd)
        pairs["D_cmd_vs_act"] = pdiff(cmd, act)
        pairs["F_cmd_vs_act_frozen"] = pdiff(cmd_f, act_f)
        for key, (dp, da) in pairs.items():
            r[key + "_mm"] = round(dp, 3)
            r[key + "_deg"] = round(da, 3)
        rows.append(r)

    out = REG / "analysis"
    out.mkdir(exist_ok=True)
    keys = ["frame", "seg", "raw_finite"]
    first = rows[0]
    for key in first:
        if key not in keys:
            keys.append(key)
    import csv
    with open(out / "align_248_per_frame.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    lines = []
    for base in ("A_raw_vs_st0", "B_st0_vs_newpair", "C_newpair_vs_cmd",
                 "D_cmd_vs_act", "E_raw_vs_act", "F_cmd_vs_act_frozen"):
        dp = np.array([r[base + "_mm"] for r in rows if r.get(base + "_mm") is not None])
        da = np.array([r[base + "_deg"] for r in rows if r.get(base + "_deg") is not None])
        first5 = next((r["frame"] for r in rows if r.get(base + "_mm", 0) > 5 or r.get(base + "_deg", 0) > 2), None)
        first50 = next((r["frame"] for r in rows if r.get(base + "_mm", 0) > 50 or r.get(base + "_deg", 0) > 12), None)
        raw_n = sum(1 for r in rows if r.get(base + "_mm") is not None)
        line = (f"{base}: {stats(dp,'mm')} | 角 {stats(da,'deg')} | "
                f"首分离(>5mm/2°)=F{first5} | 首50mm/12°帧=F{first50}")
        lines.append(line)
        print(line)
        segs = {}
        for r in rows:
            if r.get(base + "_mm") is not None:
                segs.setdefault(r["seg"], []).append(r[base + "_mm"])
        for sk in ("prepick", "pick_blend", "carry", "release_blend", "withdraw"):
            if sk in segs:
                v = np.array(segs[sk])
                lines.append(f"    [{sk}] n={len(v)} p50={np.median(v):.1f} p95={np.quantile(v,.95):.1f} max={v.max():.1f} mm")
                print(lines[-1])
    (out / "align_248_summary.txt").write_text("\n".join(lines) + "\n")

    # 修复后 trace 与冻结 trace 前 310 行逐元素一致性（物理确定性）
    same = {}
    for key in Tr_frz.files:
        if key in Tr_new.files:
            a, b = Tr_frz[key], Tr_new[key]
            if getattr(a, "shape", None) == getattr(b, "shape", None):
                same[key] = float(np.nanmax(np.abs(a.astype(float) - b.astype(float)))) if a.dtype.kind == "f" else bool(np.array_equal(a, b))
    bad = {k: v for k, v in same.items() if (v != 0.0 if isinstance(v, float) else not v)}
    print(f"[guard] replay-frozen vs replay-newpair 前 310 行共 {len(same)} 个同形字段，不一致 {len(bad)} 个: {list(bad)[:8]}")
    # extended 前 310 行应与 frozen 一致
    bad2 = []
    for key in Tr_frz.files:
        if key in Tr_ext.files:
            a, b = Tr_frz[key], Tr_ext[key]
            if getattr(a, "shape", None) == getattr(b, "shape", None):
                eq = float(np.nanmax(np.abs(a.astype(float) - b.astype(float)))) if a.dtype.kind == "f" else bool(np.array_equal(a, b))
                if eq != 0.0 and eq is not False:
                    bad2.append(key)
    print(f"[guard] replay-frozen vs replay-extended 前 310 行不一致字段: {bad2 if bad2 else '无'}")
    # extended 长尾统计
    st = Tr_ext["sim_time_s"].astype(float)
    sf_e = Tr_ext["source_frames"].astype(int)
    k840 = int(np.searchsorted(sf_e, 840))
    k828 = int(np.searchsorted(sf_e, 828))
    print(f"[clock] extended rows={len(st)} src {sf_e[0]}..{sf_e[-1]}; F840=row{k840} sim={st[k840]:.4f}; "
          f"开爪后(F828 row{k828} sim={st[k828]:.4f})→结束 {st[-1]:.4f} 共 {st[-1]-st[k828]:.3f}s; "
          f"原片结束(F840)后 {st[-1]-st[k840]:.3f}s ({len(st)-1-k840} 行)")


if __name__ == "__main__":
    main()
