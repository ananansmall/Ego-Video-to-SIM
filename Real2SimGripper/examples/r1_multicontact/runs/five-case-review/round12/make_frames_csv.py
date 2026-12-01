#!/usr/bin/env python3
"""round12 frames.csv generator.

Columns (per case, one row per trace frame, aligned to SOURCE frame / SIM time):
  source_frame, sim_time_s
  target_pad_x/y/z,      pair T_world_pad world position (frozen Stage-0 retarget)
  fk_pad_x/y/z,          command_pad_fk (issued FK) world position
  meas_pad_x/y/z,        actual_pad measured world position
  base_plan_x/y/yaw,     base_world_se2_target (planned, world)
  base_disp_x/y/yaw,     base_world_se2 (dispatched / measured, world)
  torso1..torso4_rad,    q_actual torso joints (cols 3..6)
  two_finger_gap_mm,     per-finger executed grip max*1000 (jaw gap inner mm)
  clearance_mm,          object bottom clearance above original support top
  support_load_N,        held_support_impulse (vertical load carried by fingers, N*frames)
  carry_authorized,      transport_authorized_rows
  carry_measured,        transport_confirmed_rows (actual carry after lift)
  slip_events,           regrasp_contact (finger re-contact after withdrawal)
  open_grip_while_loaded, measured_opening & held load (承重开爪)
  settled_rest,          seat_hold_rows (放稳)
The CSV is emitted at the media dir the renderer created.

Usage: make_frames_csv.py <case> <media-dir>
"""
import sys, csv, json
from pathlib import Path
import numpy as np

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
FC = ROOT / "examples/r1_multicontact/runs/five-case-review"
R12 = FC / "round12"

CASES = {
    "hot3dA": dict(pair=R12 / "hot3d/A/pair", trace=R12 / "hot3d/A/physics/multicontact_trace.npz",
                   stage0=FC / "round4/hot3d/stage0-firstpass-v1/stage0_trace.npz"),
    "hot3dB": dict(pair=R12 / "hot3d/B/pair", trace=R12 / "hot3d/B/physics/multicontact_trace.npz",
                   stage0=FC / "round4/hot3d/stage0-firstpass-v1/stage0_trace.npz"),
    "robomo": dict(pair=R12 / "robomocap_diag_right", trace=R12 / "robomocap_diag_right/physics/multicontact_trace.npz",
                   stage0=R12 / "robomocap/stage0_trace.npz"),
}

def load_npz_clean(p):
    with np.load(p, allow_pickle=True) as z:
        return {k: np.array(z[k], copy=True) for k in z.files if z[k].dtype.kind != "O"}

def main():
    case = sys.argv[1]
    media = Path(sys.argv[2])
    cfg = CASES[case]
    tr = load_npz_clean(cfg["trace"])
    pt = load_npz_clean(cfg["pair"] / "paired_targets.npz")
    s0 = load_npz_clean(cfg["stage0"])

    frames = np.asarray(tr["source_frames"], int)
    n = len(frames)
    sim = np.asarray(tr["sim_time_s"], float)

    target = np.asarray(pt["T_world_pad"], float)
    fk = np.asarray(tr["command_pad_fk"], float) if "command_pad_fk" in tr else target.copy()
    meas = np.asarray(tr["actual_pad"], float)
    base_plan = np.asarray(tr["base_world_se2_target"], float) if "base_world_se2_target" in tr else np.asarray(tr["base_world_se2"], float)
    base_disp = np.asarray(tr["base_world_se2"], float)

    # torso: q_actual columns 3..6 (0=planar_x,1=planar_y,2=planar_yaw,3=torso1..6=torso4)
    q = np.asarray(tr["q_actual"], float)
    torso = q[:, 3:7]
    grip = np.asarray(tr["executed_grip"], float)
    grip_mm = grip.max(axis=1) * 1000.
    clr = np.asarray(tr["object_clearance_mm"], float) if "object_clearance_mm" in tr else np.full(n, np.nan)
    held = np.asarray(tr["held_support_impulse"], float) if "held_support_impulse" in tr else np.zeros(n)
    auth = np.asarray(tr["transport_authorized_rows"], bool) if "transport_authorized_rows" in tr else np.zeros(n, bool)
    conf = np.asarray(tr["transport_confirmed_rows"], bool) if "transport_confirmed_rows" in tr else np.zeros(n, bool)
    regrasp = np.asarray(tr["regrasp_contact"], bool) if "regrasp_contact" in tr else np.zeros(n, bool)
    opened = np.asarray(tr["measured_opening"], bool) if "measured_opening" in tr else np.zeros(n, bool)
    seat = np.asarray(tr["seat_hold_rows"], bool) if "seat_hold_rows" in tr else np.zeros(n, bool)
    # 承重开爪: measured opening at a frame that also carried held_support_impulse>0
    open_loaded = opened & (held > 0)

    media.mkdir(parents=True, exist_ok=True)
    out_csv = media / "frames.csv"
    rows = []
    for i in range(n):
        rows.append({
            "source_frame": int(frames[i]),
            "sim_time_s": round(float(sim[i]), 4),
            "target_pad_x": round(float(target[i,0,3])*1000,1), "target_pad_y": round(float(target[i,1,3])*1000,1), "target_pad_z": round(float(target[i,2,3])*1000,1),
            "fk_pad_x": round(float(fk[i,0,3])*1000,1), "fk_pad_y": round(float(fk[i,1,3])*1000,1), "fk_pad_z": round(float(fk[i,2,3])*1000,1),
            "meas_pad_x": round(float(meas[i,0,3])*1000,1), "meas_pad_y": round(float(meas[i,1,3])*1000,1), "meas_pad_z": round(float(meas[i,2,3])*1000,1),
            "base_plan_x": round(float(base_plan[i,0]),3), "base_plan_y": round(float(base_plan[i,1]),3), "base_plan_yaw": round(float(base_plan[i,2]),3),
            "base_disp_x": round(float(base_disp[i,0]),3), "base_disp_y": round(float(base_disp[i,1]),3), "base_disp_yaw": round(float(base_disp[i,2]),3),
            "torso1_rad": round(float(torso[i,0]),4), "torso2_rad": round(float(torso[i,1]),4),
            "torso3_rad": round(float(torso[i,2]),4), "torso4_rad": round(float(torso[i,3]),4),
            "two_finger_gap_mm": round(float(grip_mm[i]),2),
            "clearance_mm": round(float(clr[i]),2) if np.isfinite(clr[i]) else "",
            "support_load_N": round(float(held[i]),4),
            "carry_authorized": int(auth[i]), "carry_measured": int(conf[i]),
            "slip_events": int(regrasp[i]),
            "open_grip_while_loaded": int(open_loaded[i]),
            "settled_rest": int(seat[i]),
        })
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # summary rows for evidence
    print(json.dumps({
        "case": case, "rows": n, "src_frame_range": [int(frames[0]), int(frames[-1])],
        "csv": str(out_csv.resolve()),
        "carry_authorized_frames": int(auth.sum()), "carry_measured_frames": int(conf.sum()),
        "slip_regrasp_frames": int(regrasp.sum()), "open_loaded_frames": int(open_loaded.sum()),
        "seat_frames": int(seat.sum()),
        "clearance_min_mm": float(np.nanmin(clr)) if np.isfinite(clr).any() else None,
    }, indent=2))
    print("CSV_DONE")

if __name__ == "__main__":
    main()
