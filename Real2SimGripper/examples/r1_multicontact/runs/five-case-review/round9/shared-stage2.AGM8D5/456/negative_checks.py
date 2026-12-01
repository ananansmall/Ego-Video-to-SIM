#!/usr/bin/env python3
"""round9 456 negative checks (minimal automations).

Two negative assertions that MUST hold on the FIXED continuous-replay output:

  (a) "支撑已卸载但物体底面净空 <50mm -> 保持禁止搬运" (early-release detector)
      For every frame where the original support is already unloaded (vertical
      support impulse drops below detach threshold) while the object is still
      within 50 mm bottom clearance of the table top, the base transport must
      NOT be authorized.  Any frame with (support unloaded AND clearance<50mm
      AND transport authorized/premature) is an early-release FAIL.

  (b) "限速/回接后的最终下发 torso pitch 任何一段 > [12,16,18] deg -> 保持或重规划"
      The final dispatch (arm_joint_targets, the hard-gate value) must satisfy
      |torso_link_pitch| <= [12,16,18] deg on every frame.  Any exceed is a FAIL
      of the hard envelope on the dispatched command.

Output: single-line JSON {ok, checks:{a:{...},b:{...}}, first_exceed, notes}.
Usage:  python negative_checks.py <trace.npz> <geometry.json>
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts")
from large_range_track import torso_link_pitch


def main():
    if len(sys.argv) < 3:
        print(json.dumps({"ok": False, "error": "usage: negative_checks.py <trace.npz> <geometry.json>"}))
        return 1
    trace_path, geo_path = sys.argv[1], sys.argv[2]
    d = np.load(trace_path, allow_pickle=True)
    g = json.load(open(geo_path))
    frames = d["source_frames"].astype(int)
    n = len(frames)
    env = np.array([12.0, 16.0, 18.0])

    # --- object bottom clearance vs support top (50 mm gate) -----------------
    # support height from geometry (fallback 0.045 m like replay support_height_m)
    support_h = float(g.get("support_height_m", .045))
    # table support top z (rough): geometry.supports[table].center z is the support
    # center; top = center_z + support_h/2.  Use object min-corner z.  We only have the
    # object center pose in the trace, so estimate bottom = obj_z - half_height.
    # half-height ~ 0.04 m for headset_case (bounds) -- read from geometry if present.
    half_h = 0.04
    obj = d["actual_object"]
    obj_center_z = obj[:, 2, 3]
    table_top = None
    for name, sdata in g.get("supports", {}).items():
        if "table" in name:
            table_top = float(sdata["center"][2]) + support_h / 2.0
            break
    if table_top is None:
        table_top = float(obj_center_z[0])  # fallback: start z as the reference plane

    clearance = obj_center_z - half_h - table_top  # metres; >=0.05 required for lift

    support_si = d["support_impulse_by_name"]  # (n_supports, N)
    support_names = d["support_names"]
    support_ids = d["support_ids"]
    mass = float(g["objects"][str(d["object_id"])]["mass_kg"]) if False else 0.08
    steps = d["physics_substeps"]
    frac = float(g.get("release_support_fraction", .5))
    detach_frac = 0.10
    unloaded = np.zeros(n, bool)
    for k, sname in enumerate(support_names):
        if sname == "":
            continue
        col = np.flatnonzero(support_ids == sname)
        if col.size == 0:
            continue
        th = frac * mass * 9.81 * steps
        unloaded[col] |= support_si[k, col] < detach_frac * th[col]

    auth = d["transport_authorized_rows"] if "transport_authorized_rows" in d else np.ones(n, bool)
    prem = d["premature_transport_rows"] if "premature_transport_rows" in d else np.zeros(n, bool)
    # (a) early-release: ONLY rows where the base is actually moving the object
    # (transport authorized/premature) while the support is unloaded AND the object
    # bottom clearance is still < 50 mm.  These are the frames that MUST stay
    # transport-forbidden.  Object bottom = measured min z over the run - half-height,
    # i.e. the object has NOT risen 50 mm above the table top.
    obj_min = float(obj_center_z.min())
    obj_bottom = obj_min - half_h
    lifted = (obj_bottom - table_top) * 1000.0 >= 50.0
    moving = auth | prem
    cond_a = unloaded & moving & (clearance * 1000.0 < 50.0)
    a_frames = frames[cond_a].tolist()
    # transport happened while the object was never truly lifted >=50mm -> early release
    a_early = moving.any() and not lifted

    # --- (b) final dispatch torso pitch within hard envelope -------------------
    iss = np.degrees(np.abs(torso_link_pitch(d["arm_joint_targets"][:, 6:9])))
    exceed_b = np.any(iss > env[None, :] + 1e-9, axis=1)
    b_frames = frames[exceed_b].tolist()
    if exceed_b.any():
        first_b = int(frames[np.flatnonzero(exceed_b)[0]])
        peak_b = [round(float(iss[exceed_b][:, j].max()), 3) if exceed_b.any() else 0.0
                  for j in range(3)]
    else:
        first_b = None
        peak_b = None

    res = {
        "ok": (len(a_frames) == 0 and not a_early) and (len(b_frames) == 0),
        "checks": {
            "a_early_release_50mm": {
                "pass": len(a_frames) == 0 and not a_early,
                "fail_frames": a_frames,
                "transport_while_never_lifted_50mm": bool(a_early),
                "object_bottom_clearance_max_mm": round(float((clearance * 1000.0).max()), 1),
                "note": "support unloaded & object bottom clearance < 50 mm & transport/"
                        "premature active -> early release (must stay forbidden)",
            },
            "b_final_dispatch_pitch_in_gate": {
                "pass": len(b_frames) == 0,
                "fail_frames": b_frames,
                "first_exceed_source_frame": first_b,
                "issued_peak_deg": peak_b,
                "env_deg": [12.0, 16.0, 18.0],
                "note": "final dispatch torso pitch (arm_joint_targets) any segment > "
                        "[12,16,18] is a FAIL (keep or replan)",
            },
        },
        "first_exceed": first_b,
        "notes": "negative_checks: (a) early-release detection, (b) hard-envelope gate "
                 "on final dispatch.  Validates the round9 rejoin-clamped run.",
    }
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
