#!/usr/bin/env python3
"""逐级误差统计：有效数、P95、最大值、最大值所在源帧、首次超差帧（超过阈值）、超差帧数。

阈值依据 docs/21_retarget_render_acceptance.md:36 的黑红门槛建议与 :9 的 50 mm 单帧计数参考：
位置单帧超差阈值 50 mm、姿态 12°；base 平移 0.05 m、base 偏航 12°。
误差列逐位来自 unified_trajectory_report.py 的 trajectory_errors.csv（不重算），
P95/max 与 metrics.json 交叉核对，不一致则报 error。
用法：error_stats.py TRAJ_ERRORS.csv METRICS.json OUT.json
"""
import csv
import json
import sys

import numpy as np

traj_path, metrics_path, out_path = sys.argv[1:4]

AXES = {
    "stage0fk_vs_retarget(ik plan FK vs pair)": ("ik_pos_mm", 50.0, "ik_ori_deg", 12.0),
    "physics_vs_command_axis(actual vs commanded)": ("phys_cmd_pos_mm", 50.0, "phys_cmd_ori_deg", 12.0),
    "phys_vs_stage0(actual vs pair reference)": ("phys_vs_stage0_pos_mm", 50.0, "phys_vs_stage0_ori_deg", 12.0),
    "object_phys_vs_stage0": ("obj_phys_vs_stage0_pos_mm", 50.0, "obj_phys_vs_stage0_ori_deg", 12.0),
    "base_phys_vs_plan": ("base_phys_vs_plan_xy_m", 0.05, "base_phys_vs_plan_yaw_deg", 12.0),
}
METRICS_KEY = {
    "stage0fk_vs_retarget(ik plan FK vs pair)": "ik_fk_vs_optimized_pair",
    "physics_vs_command_axis(actual vs commanded)": "physics_vs_command_axis",
    "phys_vs_stage0(actual vs pair reference)": "physics_vs_stage0_same_source",
    "object_phys_vs_stage0": "object_physics_vs_stage0",
    "base_phys_vs_plan": "base_physics_vs_plan",
}

rows = []
with open(traj_path) as f:
    for r in csv.DictReader(f):
        rows.append(r)
metrics = json.load(open(metrics_path))

stats = {"error_csv": traj_path, "rows": len(rows), "threshold_basis":
         "docs/21_retarget_render_acceptance.md:36 (black-vs-red gate 12 deg; :9 uses 50 mm as the "
         "per-frame exceedance reference) -> position 50 mm / 0.05 m, orientation 12 deg per frame",
         "axes": {}}

for label, (pc, pt, oc, ot) in AXES.items():
    def series(colname):
        if rows and colname not in rows[0]:
            return np.full(len(rows), np.nan)
        return np.asarray([float(r[colname]) if r.get(colname, "") not in ("", "nan", "NaN") else np.nan
                           for r in rows])
    p = series(pc)
    o = series(oc)
    sf = np.asarray([int(r["source_frame"]) for r in rows])
    axis = {}
    for kind, v, thr in (("position", p, pt), ("orientation_deg", o, ot)):
        valid = np.isfinite(v)
        if valid.any():
            vv = v[valid]
            imax = int(np.nanargmax(np.where(valid, v, -np.inf)))
            exceed = valid & (v > thr)
            first = int(sf[np.argmax(exceed)]) if exceed.any() else None
            axis[kind] = {
                "column": kind == "position" and pc or oc,
                "valid_n": int(valid.sum()), "total_rows": len(rows),
                "p95": float(np.percentile(vv, 95)), "max": float(vv.max()),
                "max_at_source_frame": int(sf[imax]),
                "threshold": thr,
                "first_exceed_source_frame": first,
                "exceed_frames": int(exceed.sum()),
            }
        else:
            axis[kind] = {"column": kind == "position" and pc or oc,
                          "valid_n": 0, "not_applicable": "column entirely missing/empty"}
    mk = METRICS_KEY[label]
    axis["metrics_crosscheck"] = {}
    mblock = metrics.get(mk)
    if isinstance(mblock, dict):
        for sub in ("", "orientation"):
            blk = mblock if not sub else mblock.get(sub, {})
            if not blk:
                continue
            key = "position" if not sub else "orientation_deg"
            if key in axis and axis[key].get("valid_n", 0) > 0:
                mp95 = blk.get("p95")
                mmax = blk.get("max")
                mvalid = blk.get("valid_frames")
                okp = mp95 is None or abs(mp95 - axis[key]["p95"]) <= 1e-6 * max(1.0, abs(mp95))
                okm = mmax is None or abs(mmax - axis[key]["max"]) <= 1e-6 * max(1.0, abs(mmax))
                okv = mvalid is None or int(mvalid) == axis[key]["valid_n"]
                axis["metrics_crosscheck"][key] = {
                    "metrics_p95": mp95, "metrics_max": mmax, "metrics_valid_frames": mvalid,
                    "match": bool(okp and okm and okv)}
    stats["axes"][label] = axis

with open(out_path, "w") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)
for label, axis in stats["axes"].items():
    pos = axis.get("position", {})
    ori = axis.get("orientation_deg", {})
    print(f"{label}: pos valid={pos.get('valid_n')} p95={pos.get('p95', 'NA')} max={pos.get('max', 'NA')} "
          f"first_exceed={pos.get('first_exceed_source_frame')} | ori valid={ori.get('valid_n')} "
          f"p95={ori.get('p95', 'NA')} first_exceed={ori.get('first_exceed_source_frame')} | "
          f"crosscheck={axis['metrics_crosscheck']}")
mismatch = [l for l, a in stats["axes"].items()
            if any(not v.get("match", True) for v in a["metrics_crosscheck"].values())]
print("crosscheck mismatch:", mismatch or "none")
sys.exit(1 if mismatch else 0)
