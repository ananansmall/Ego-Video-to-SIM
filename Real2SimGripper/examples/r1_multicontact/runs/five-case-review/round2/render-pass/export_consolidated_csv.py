#!/usr/bin/env python3
"""按源帧导出合并逐帧 CSV：Stage0/参考指垫、接触优化后 pair、下发命令、IK FK 误差、
实际指垫、实际物体、底盘、躯干、双指接触、指定支撑载荷、开爪事件。

数据来源（不造数，缺列写空）：
  trace: multicontact_trace.npz / exec_trace.npz（实测、接触、支撑、开爪、命令）
  pair:  paired_targets.npz（接触优化后参考 T_world_pad；无 Stage 0 冻结 trace 时即参考轴）
  报告:  trajectory_errors.csv（逐级误差，逐位引用不重算）
  审计:  contact_replay_frames.csv（躯干关节角等审计列，若存在则并入）

每行 = trace 的一行（其 source_frame 列即源帧）。
命令轴标签、参考轴标签写入首部注释行与 pad_ref_kind / command_axis_kind 列。
用法：export_consolidated_csv.py TRACE.npz [PAIR.npz] TRAJ_ERRORS.csv [--contact CONTACT.csv] OUT.csv
"""
import csv
import sys

import numpy as np

trace_path = sys.argv[1]
argv = sys.argv[2:]
contact_csv = argv[argv.index("--contact") + 1] if "--contact" in argv else None
rest = [a for i, a in enumerate(argv) if not a.startswith("--") and
        (i == 0 or argv[i - 1] != "--contact")]
pair_path = None
traj_path = None
out_path = rest[-1]
candidates = rest[:-1]
for c in candidates:
    if c.endswith(".npz") and "paired" in c:
        pair_path = c
    elif c.endswith(".csv"):
        traj_path = c

T = np.load(trace_path, allow_pickle=False)
rows = len(T["source_frames"])


def col(name, arr=None):
    a = np.asarray(T[name]) if name in T.files else None
    return a


def get(name):
    a = col(name)
    return a if a is not None else [None] * rows


src = np.asarray(T["source_frames"], int)
sim_time = [f"{float(v):.6f}" for v in get("sim_time_s")] if "sim_time_s" in T.files else [""] * rows
if "sim_time_s" in T.files:
    sim_time = [f"{float(v):.6f}" for v in np.asarray(T["sim_time_s"], float)]
elif "physics_substeps" in T.files and "dt" in T.files:
    sim_time = [f"{float(s)*float(T['dt']):.6f}" for s in np.asarray(T["physics_substeps"], float)]
else:
    sim_time = [""] * rows
playback = [f"{k / float(T['playback_fps']):.6f}" if "playback_fps" in T.files else ""
            for k in range(rows)]


def pose_trans(name):
    if name not in T.files:
        return [["", "", ""] for _ in range(rows)], [""] * rows, ""
    a = np.asarray(T[name], float).reshape(rows, 4, 4)
    valid = np.isfinite(a[:, :3, 3]).all(axis=1)
    xyz = [[f"{a[i,0,3]:.6f}", f"{a[i,1,3]:.6f}", f"{a[i,2,3]:.6f}"] if valid[i] else ["", "", ""]
           for i in range(rows)]
    return xyz, valid, "trace." + name


pad_xyz, pad_valid, pad_src = pose_trans("actual_pad")
obj_xyz, obj_valid, obj_src = pose_trans("actual_object")
cmd_xyz, cmd_valid, cmd_src = pose_trans("commanded_pad")
if cmd_src == "" and "target_pad" in T.files:
    cmd_xyz, cmd_valid, cmd_src = pose_trans("target_pad")
ref_kind = ""
ref_xyz = [["", "", ""] for _ in range(rows)]
if "source_pad" in T.files:
    ref_xyz, ref_valid, ref_kind = pose_trans("source_pad")
elif pair_path is not None:
    P = np.load(pair_path, allow_pickle=False)
    pw = np.asarray(P["T_world_pad"], float).reshape(len(P["T_world_pad"]), 4, 4)
    sf = np.asarray(P["src_frames"], int)
    lut = {int(f): i for i, f in enumerate(sf)}
    ref_kind = "pair.T_world_pad (contact-optimized retarget reference, annotation-derived)"
    if "valid" in P.files:
        observed = np.asarray(P["valid"], bool).reshape(len(P["valid"]), -1)
        observed = observed.all(axis=1) if observed.ndim == 2 else observed.astype(bool)
    else:
        observed = np.ones(len(sf), bool)
    for i, f in enumerate(src):
        j = lut.get(int(f))
        if j is not None and observed[j]:
            ref_xyz[i] = [f"{pw[j,0,3]:.6f}", f"{pw[j,1,3]:.6f}", f"{pw[j,2,3]:.6f}"]

bil = get("bilateral")
bil_l = get("bilateral_left") if "bilateral_left" in T.files else [""] * rows
bil_s = get("bilateral_substeps")
bil_sl = get("bilateral_substeps_left")
sup_col = get("support_collision_substeps")
sup_only = get("support_only_substeps")
ground = get("ground_contact_substeps")
held_imp = get("held_support_impulse")
rel_auth = get("authorized_release")
rel_auth_l = get("authorized_release_left")
meas_open = get("measured_opening")
meas_open_l = get("measured_opening_left")
withdr = get("withdrawal_clear")
base = get("base_se2")
rel_idx = [list(np.asarray(T["release_event_indices"], int)) if "release_event_indices" in T.files else [],
           list(np.asarray(T["release_event_source_frames"], int)) if "release_event_source_frames" in T.files else []]

sup_names = ""
if "support_names" in T.files:
    sup_names = ",".join(dict.fromkeys(map(str, np.asarray(T["support_names"]).ravel().tolist())))
sup_imp_by_name = {}
if "support_impulse_by_name" in T.files:
    sib = np.asarray(T["support_impulse_by_name"], float)
    sn = [str(s) for s in np.asarray(T["support_names"]).ravel()] if "support_names" in T.files else []
    if sib.ndim == 2 and len(sn) == sib.shape[0] and sib.shape[0] != sib.shape[1]:
        sup_imp_by_name = {n: [f"{v:.4f}" for v in sib[i]] for i, n in enumerate(sn)}  # (names, rows)
    elif sib.ndim == 2 and len(sn) == sib.shape[1]:
        sup_imp_by_name = {n: [f"{v:.4f}" for v in sib[:, i]] for i, n in enumerate(sn)}  # (rows, names)
    else:
        sup_imp_by_name = {}
        print(f"WARNING: support_impulse_by_name shape {sib.shape} vs support_names {sn}; "
              "per-name load columns left empty (no name-to-column mapping)")

# 逐级误差列（逐位引用报告 trajectory_errors.csv，不重算）
err = {}
if traj_path:
    with open(traj_path) as f:
        for r in csv.DictReader(f):
            err[int(r["source_frame"])] = r
ERR_COLS = ["ik_pos_mm", "ik_ori_deg", "phys_cmd_pos_mm", "phys_cmd_ori_deg",
            "phys_vs_stage0_pos_mm", "phys_vs_stage0_ori_deg",
            "obj_phys_vs_stage0_pos_mm", "obj_phys_vs_stage0_ori_deg",
            "base_phys_vs_plan_xy_m", "base_phys_vs_plan_yaw_deg"]

# 审计列（躯干等），按 source_frame 对齐并入
audit = {}
audit_cols = []
if contact_csv:
    with open(contact_csv) as f:
        rd = csv.DictReader(f)
        audit_cols = [c for c in rd.fieldnames if c.startswith("torso_") or c in
                      ("robot_support_collision_steps", "base_x_m", "base_y_m", "base_yaw_deg")]
        for r in rd:
            audit[int(r["source_frame"])] = r

HEAD_NOTE = ("# per-frame consolidated record. pad_ref = %s; actual_pad source = %s; "
             "command axis source = %s; error columns are copied verbatim from %s; "
             "empty cell = field missing (see report metrics.json missing_fields)"
             % (ref_kind or "MISSING", pad_src or "MISSING", cmd_src or "MISSING",
                traj_path or "NONE"))

base_header = ["source_frame", "sim_time_s", "playback_t_s",
               "pad_ref_x_m", "pad_ref_y_m", "pad_ref_z_m", "pad_ref_kind",
               "commanded_pad_x_m", "commanded_pad_y_m", "commanded_pad_z_m", "command_axis_kind",
               "actual_pad_x_m", "actual_pad_y_m", "actual_pad_z_m",
               "actual_object_x_m", "actual_object_y_m", "actual_object_z_m",
               "base_x_m", "base_y_m", "base_yaw_deg",
               "bilateral_right", "bilateral_left", "bilateral_substeps_right", "bilateral_substeps_left",
               "support_collision_substeps", "support_only_substeps", "ground_contact_substeps",
               "held_support_impulse_Ns", "support_names", "support_load_columns",
               "release_authorized_right", "release_authorized_left",
               "measured_opening_right", "measured_opening_left", "withdrawal_clear",
               "release_event_rows;src_frames"] + ERR_COLS + audit_cols
support_col_names = list(sup_imp_by_name)
out_header = base_header[:29] + ["support_load_" + n for n in support_col_names] + base_header[30:]
# 注意：若 trace 没有 held_support_impulse 等字段，列仍保留（值为空），便于跨样本对齐。

with open(out_path, "w") as f:
    f.write(HEAD_NOTE + "\n")
    w = csv.writer(f)
    w.writerow(out_header)
    for i in range(rows):
        sf = int(src[i])
        e = err.get(sf, {})
        a = audit.get(sf, {})
        row = [sf, sim_time[i], playback[i],
               *ref_xyz[i], ref_kind,
               *cmd_xyz[i], cmd_src,
               *pad_xyz[i],
               *obj_xyz[i],
               (f"{float(base[i][0]):.6f}" if base[i] is not None else ""),
               (f"{float(base[i][1]):.6f}" if base[i] is not None else ""),
               (f"{float(base[i][2]):.6f}" if base[i] is not None else ""),
               (int(bil[i]) if bil[i] is not None else ""),
               (int(bil_l[i]) if bil_l[i] is not None and bil_l[i] != "" else ""),
               (int(bil_s[i]) if bil_s[i] is not None else ""),
               (int(bil_sl[i]) if bil_sl[i] is not None and bil_sl[i] != "" else ""),
               (int(sup_col[i]) if sup_col[i] is not None else ""),
               (int(sup_only[i]) if sup_only[i] is not None else ""),
               (int(ground[i]) if ground[i] is not None else ""),
               (f"{float(held_imp[i]):.6f}" if held_imp[i] is not None else ""),
               sup_names,
               *[sup_imp_by_name[n][i] if n in sup_imp_by_name else "" for n in support_col_names],
               (int(rel_auth[i]) if rel_auth[i] is not None else ""),
               (int(rel_auth_l[i]) if rel_auth_l[i] is not None and rel_auth_l[i] != "" else ""),
               (f"{float(meas_open[i]):.4f}" if meas_open[i] is not None else ""),
               (f"{float(meas_open_l[i]):.4f}" if meas_open_l[i] is not None and meas_open_l[i] != "" else ""),
               (int(withdr[i]) if withdr[i] is not None else ""),
               (";".join(map(str, rel_idx[0])) + (";src:" + ";".join(map(str, rel_idx[1])) if rel_idx[1] else "")),
               *[e.get(c, "") for c in ERR_COLS],
               *[a.get(c, "") for c in audit_cols],
        ]
        w.writerow(row)
print(f"wrote {rows} rows x {len(out_header)} cols -> {out_path}")
