#!/usr/bin/env python3
"""优先问题取证：F178 开爪后 14.17 mm 横移的物理归因。

对照开爪前后（F172..F186）物体速度、角速度、双指残余接触、桌面承重与实际落点，
输出 release_attribution.csv / release_attribution.json 与逐行明细。

口径：
- max_xy_motion_mm = audit_contact_replay.py:126 的 maximum_xy_motion_mm（独立窗口
  F178..F183 内物体 COM 相对窗口首行 F178 的水平位移峰值）＝14.172055…mm。
- 结论类证据全部从本机 five-case-review/hoi4d/multicontact_trace.npz（sha256
  与冻结 SAME）与 after/paired_targets.npz 实测重算。
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
TRACE = ROOT / "examples/r1_multicontact/runs/five-case-review/hoi4d/multicontact_trace.npz"
OUT = Path(__file__).resolve().parent
PKG = ROOT / "examples/r1_multicontact/runs/humannet-alignment-20261117/hoi4d-clearance-guard/after"

t = np.load(TRACE, allow_pickle=False)
p = np.load(PKG / "paired_targets.npz", allow_pickle=False)
sf = t["source_frames"].astype(int)
steps = t["physics_substeps"].astype(int)
dt = steps / 250.0
obj = t["actual_object"].astype(float)
pad = t["actual_pad"].astype(float)
cmd = t["commanded_pad"].astype(float)
bil = t["bilateral_substeps"].astype(int)
bilb = t["bilateral"].astype(bool)
opening = t["measured_opening"].astype(bool)
withdraw = t["withdrawal_clear"].astype(bool)
sup = t["support_only_substeps"].astype(int)
held = t["held_support_impulse"].astype(float)
supimp = t["support_impulse_by_name"].astype(float)[0]
ref = p["T_world_object"].astype(float)
ref_pad = p["T_world_pad"].astype(float)

top_z = 0.5070445522806  # geometry.supports.table.center[2]（盒顶面即桌顶，add_supports height=0.045 默认未用）
ext = np.array([0.063787, 0.057127, 0.130931])  # provenance estimated_body_extents_m
half = ext / 2
corners = np.array([[sx*half[0], sy*half[1], sz*half[2]]
                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def box_zmin_xy(R, cm):
    c = corners @ R.T + cm
    return c[:, 2].min(), c[:, 2].argmin()


def box_bottom_tilt(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


# ---- 事件行 ----
event = int(np.flatnonzero(t["release_event_indices_placeholder"])[0]) if False else 146
opened_first = int(np.flatnonzero(opening & ~np.r_[False, opening[:-1]])[0])
# 复算 audit 独立窗口
bound = int(t["release_event_indices"][0]) + 1
bound = 156
clear = np.flatnonzero(withdraw[event:bound]) + event
i0 = int(clear[0])
i1 = i0
while i1 < bound and sup[i1] == steps[i1] and t["support_ids"][i1] == t["support_ids"][event]:
    i1 += 1
i1 -= 1
xy = obj[i0:i1+1, :2, 3]
max_xy = float(np.linalg.norm(xy - xy[0], axis=1).max() * 1000)

# ---- 逐行明细 ----
rows = np.arange(135, 156)
rec = {}
rec["max_xy_motion_mm"] = max_xy
rec["independent_window"] = [int(sf[i0]), int(sf[i1])]
rec["event_row"] = event
rec["opened_first_row"] = opened_first
rec["opened_source_frame"] = int(sf[opened_first])
rec["table_top_z_m"] = top_z
rec["object_extents_m"] = ext.tolist()

detail = []
pos = obj[:, :3, 3]
vel = np.zeros_like(pos)
for i in range(1, len(pos)):
    vel[i] = (pos[i] - pos[i-1]) / dt[i]
for i in rows:
    R = obj[i, :3, :3]
    cm = obj[i, :3, 3]
    zmin, low_idx = box_zmin_xy(R, cm)
    low = (corners[low_idx] @ R.T + cm)
    pivot_dist = float(np.linalg.norm(cm[:2] - low[:2]) * 1000)
    tilt = box_bottom_tilt(R)
    # 角速度（相对上一行）
    dR = R @ obj[i-1, :3, :3].T
    angvel = float(np.degrees(Rotation.from_matrix(dR).magnitude()) / dt[i])
    Rr = ref[i, :3, :3]
    ref_tilt = box_bottom_tilt(Rr)
    rot_err = float(np.degrees(Rotation.from_matrix(R @ Rr.T).magnitude()))
    detail.append(dict(
        row=int(i), F=int(sf[i]), t_s=float(t["sim_time_s"][i]),
        obj_xy_mm=[float(x) for x in cm[:2] * 1000], obj_z_mm=float(cm[2] * 1000),
        zmin_mm=float(zmin * 1000), lift_mm=float((zmin - top_z) * 1000),
        vxy_mm_s=float(np.linalg.norm(vel[i, :2]) * 1000), vz_mm_s=float(vel[i, 2] * 1000),
        angvel_deg_s=angvel, bottom_tilt_deg=tilt, ref_tilt_deg=ref_tilt,
        rot_err_to_pair_deg=rot_err, pivot_dist_mm=pivot_dist,
        bilateral_steps=int(bil[i]), bilateral=bool(bilb[i]),
        support_only_steps=int(sup[i]), held_impulse_ns=float(held[i]),
        support_impulse_ns=float(supimp[i]), opening=bool(opening[i]),
        withdrawal=bool(withdraw[i]), pad_obj_dist_mm=float(np.linalg.norm(pad[i, :3, 3] - cm) * 1000)))
rec["rows"] = detail

# ---- 窗口统计（开爪前后 3 帧各取速度/角速度/残余接触） ----
def window_stats(a, b):
    s = dict(
        vxy_p50=float(np.median(np.linalg.norm(vel[a:b, :2], axis=1)) * 1000),
        vxy_max=float(np.linalg.norm(vel[a:b, :2], axis=1).max() * 1000),
        vz_max=float(np.abs(vel[a:b, 2]).max() * 1000),
        angvel_max=float(max(float(np.degrees(Rotation.from_matrix(obj[i, :3, :3] @ obj[i-1, :3, :3].T).magnitude()) / dt[i]) for i in range(a, b))),
        bilateral_steps_sum=float(bil[a:b].sum()),
        support_only_full_rows=int((sup[a:b] == steps[a:b]).sum()),
        held_sum=float(held[a:b].sum()),
        support_impulse_p50=float(np.median(supimp[a:b])))
    return s

rec["pre_open_stats"] = window_stats(141, 147)     # F172..F177（开爪前，仍持握）
rec["post_open_stats"] = window_stats(147, 152)    # F178..F183（独立窗口首6帧）
rec["settle_late_stats"] = window_stats(152, 156)  # F183..F186（片尾扰动）

rec["landing_vs_pair_final_mm"] = {
    "xy": float(np.linalg.norm(obj[-1, :2, 3] - ref[-1, :2, 3]) * 1000),
    "z_mm": float((obj[-1, 2, 3] - ref[-1, 2, 3]) * 1000),
    "rot_err_deg": float(np.degrees(Rotation.from_matrix(obj[-1, :3, :3] @ ref[-1, :3, :3].T).magnitude()))}
rec["carry_inhand_slip_max_mm"] = None  # 补在下面

# carry 段物体系滑移（F62..F175，与 gate 口径一致）
ci0, ci1 = 62 - 31, 175 - 31
objp = np.einsum("fij,fj->fi", pad[ci0:ci1+1, :3, :3].transpose(0, 2, 1),
                 (obj[ci0:ci1+1, :3, 3] - pad[ci0:ci1+1, :3, 3])) * 1000
slip = np.linalg.norm(objp - objp[0], axis=1)
rec["carry_inhand_slip_max_mm"] = float(slip.max())
rec["carry_inhand_slip_p50_mm"] = float(np.median(slip))
rec["carry_max_lift_mm"] = float(max(
    float((box_zmin_xy(obj[i, :3, :3], obj[i, :3, 3])[0] - top_z) * 1000) for i in range(ci0, ci1+1)))
rec["pad_retreat_F178_to_F186_mm"] = float(np.linalg.norm(pad[147, :3, 3] - pad[155, :3, 3]) * 1000)
rec["commanded_pad_retreat_F178_to_F186_mm"] = float(np.linalg.norm(cmd[147, :3, 3] - cmd[155, :3, 3]) * 1000)

(OUT / "release_attribution.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
import csv as _csv
with (OUT / "release_attribution.csv").open("w", newline="") as f:
    w = _csv.DictWriter(f, fieldnames=list(detail[0].keys()))
    w.writeheader()
    w.writerows(detail)
print(json.dumps(rec, indent=2, ensure_ascii=False))
print("wrote", OUT / "release_attribution.json", OUT / "release_attribution.csv")
