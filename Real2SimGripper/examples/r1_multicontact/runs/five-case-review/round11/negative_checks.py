#!/usr/bin/env python3
"""round11 negative checks + per-frame scene-rearrangement audit.

Semantics are aligned with check8_v2 lift_off and the round9 negative_checks:
the object's COLLISION-GEOMETRY BOTTOM clearance is always measured against the
ORIGINAL (first) support's top surface — the "原支撑" — not the per-row current
support.  This is the 50 mm lift gate and the 40 mm no-carry rule.

  (a) "支撑已卸载但净空<50mm -> 保持禁止搬运" (early-release detector)
      For every frame where the ORIGINAL support's vertical impulse is already
      below the detach threshold (support unloaded) while the object's bottom
      clearance vs the original support top is still < 50 mm, the base transport
      must NOT be authorized / premature.  Any such frame is a FAIL.

  (b) "40mm 净空禁止搬运": while the object bottom clearance vs the original
      support top is < 40 mm, carriage (transport auth|premature) is forbidden
      even after a premature detach.

  (c) 最终下发 torso pitch 任何一段 > [12,16,18] deg -> 保持或重规划 (hard-envelope
      gate on the FINAL dispatch arm_joint_targets).  Any exceed is a FAIL.

The 456 F102-104 failing trace (round9 shared-stage2 fixed-output) is used as a
REPRODUCTION: on that trace (a)/(b) MUST flag the violation (the object is dragged,
bottom clearance stays < 50 mm while transport is authorized).  On the round11
candidate output the same check is run and PASS means 0 flagged frames.

Output: single-line JSON {ok, checks:{a:{...},b:{...},c:{...}},
repro_456_f102:{...}, scene_rearrange:{per_frame:[...]}}.
Usage:
  python negative_checks.py <trace.npz> <geometry.json>
       [--repro <round9_trace.npz> <round9_geometry.json>]
       [--window F0 F1] [--object name] [--half-z METRES]
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts")
from large_range_track import torso_link_pitch

ENV_DEG = np.array([12.0, 16.0, 18.0])
DETACH_FRAC = 0.10


def object_half_z(g, obj_name=None, forced=None):
    """Object collision-geometry half-height in z (metres)."""
    if forced is not None:
        return float(forced)
    try:
        import trimesh
    except Exception:
        trimesh = None
    cands = [obj_name] if obj_name else []
    cands += list(g.get("objects", {}).keys())
    for name in cands:
        od = g.get("objects", {}).get(name, {})
        for mk in ("collision_mesh", "mesh"):
            p = od.get(mk)
            if p and trimesh is not None:
                try:
                    b = trimesh.load(p).bounds
                    return float(np.max(np.abs(b), axis=0)[2])
                except Exception:
                    continue
    return float(g.get("support_height_m", .045)) / 2.


def support_top_z(g, support_name):
    """Support collision top in z (box: center_z + height/2; mesh: center_z + half)."""
    sd = g.get("supports", {}).get(support_name)
    if sd is None:
        return None
    h = float(g.get("support_height_m", .045))
    return float(sd["center"][2]) + h / 2.


def load_gates(trace_path, geo_path, window=None, forced_half=None):
    d = np.load(trace_path, allow_pickle=True)
    g = json.load(open(geo_path))
    frames = d["source_frames"].astype(int)
    n = len(frames)
    obj_name = str(d["object_id"]) if "object_id" in d.files else None
    half_z = object_half_z(g, obj_name, forced_half)

    sup_names = [str(s) for s in d["support_names"]]
    sup_si = d["support_impulse_by_name"]
    support_ids = d["support_ids"]
    steps = d["physics_substeps"]
    objs = g.get("objects", {})
    mass = float(next(iter(objs.values()))["mass_kg"]) if objs else .08
    if obj_name and obj_name in objs:
        mass = float(objs[obj_name]["mass_kg"])
    frac = float(g.get("release_support_fraction", .5))
    th = frac * mass * 9.81 * steps / 250.0

    # original support = first non-empty support id in the trace (the 原支撑)
    nz = [str(s) for s in support_ids if str(s)]
    orig_support = nz[0] if nz else None
    orig_top = support_top_z(g, orig_support) if orig_support else None

    unloaded_orig = np.zeros(n, bool)
    for k, nm in enumerate(sup_names):
        if nm == orig_support:
            col = np.flatnonzero(support_ids == nm)
            unloaded_orig[col] |= sup_si[k, col] < DETACH_FRAC * th[col]

    obj = d["actual_object"] if "actual_object" in d.files else d["T_world_object"]
    obj_z = np.asarray(obj, float)[:, 2, 3]
    clear_mm = np.full(n, np.inf)
    if orig_top is not None and half_z is not None:
        clear_mm = (obj_z - half_z - orig_top) * 1000.0

    auth = d["transport_authorized_rows"] if "transport_authorized_rows" in d.files else np.ones(n, bool)
    prem = d["premature_transport_rows"] if "premature_transport_rows" in d.files else np.zeros(n, bool)
    moving = np.asarray(auth, bool) | np.asarray(prem, bool)

    cond_a = unloaded_orig & moving & (clear_mm < 50.0)
    cond_b = moving & (clear_mm < 40.0)
    iss = np.degrees(np.abs(torso_link_pitch(d["arm_joint_targets"][:, 6:9])))
    cond_c = np.any(iss > ENV_DEG[None, :] + 1e-9, axis=1)

    out = dict(
        n=int(n), orig_support=orig_support, obj_half_z_m=half_z,
        clear_min_mm=float(np.nanmin(clear_mm[np.isfinite(clear_mm)]))
        if np.any(np.isfinite(clear_mm)) else None,
        clear_max_mm=float(np.nanmax(clear_mm[np.isfinite(clear_mm)]))
        if np.any(np.isfinite(clear_mm)) else None,
        a_frames=frames[cond_a].tolist(), a_count=int(cond_a.sum()),
        a_first=int(frames[np.flatnonzero(cond_a)[0]]) if cond_a.any() else None,
        b_frames=frames[cond_b].tolist(), b_count=int(cond_b.sum()),
        b_first=int(frames[np.flatnonzero(cond_b)[0]]) if cond_b.any() else None,
        c_frames=frames[cond_c].tolist(), c_count=int(cond_c.sum()),
        c_first=int(frames[np.flatnonzero(cond_c)[0]]) if cond_c.any() else None,
        c_issued_peak_deg=[round(float(iss[cond_c][:, j].max()), 3) if cond_c.any() else 0.0
                           for j in range(3)],
        unloaded_orig_count=int(unloaded_orig.sum()),
        moving_count=int(moving.sum()),
        transport_auth_count=int(np.asarray(auth, bool).sum()),
        transport_prem_count=int(np.asarray(prem, bool).sum()),
    )
    return d, out, frames, clear_mm, unloaded_orig, moving


def per_frame_table(d, frames, clear_mm, unloaded, moving, window):
    rows = []
    a0, a1 = window
    support_ids = d["support_ids"]
    auth = d["transport_authorized_rows"]
    prem = d["premature_transport_rows"]
    bil = d["bilateral_substeps"]
    lock = d["transport_lock_rows"] if "transport_lock_rows" in d.files else np.zeros(len(frames), bool)
    conf = d["transport_confirmed_rows"] if "transport_confirmed_rows" in d.files else np.zeros(len(frames), bool)
    for i in range(a0, min(a1 + 1, len(frames))):
        _clr = float(clear_mm[i]) if np.isfinite(clear_mm[i]) else None
        _flags = ""
        if _clr is not None:
            if unloaded[i] and moving[i] and _clr < 50.0:
                _flags += "A"
            if moving[i] and _clr < 40.0:
                _flags += "B"
        rows.append(dict(
            source_frame=int(frames[i]),
            support=str(support_ids[i]),
            clearance_mm=_clr,
            support_unloaded=bool(unloaded[i]),
            moving=bool(moving[i]),
            bil_substeps=int(bil[i]),
            transport_authorized=int(auth[i]),
            transport_premature=int(prem[i]),
            transport_lock=int(lock[i]),
            transport_confirmed=int(conf[i]),
            flags=_flags,
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("geometry")
    ap.add_argument("--repro", nargs=2, metavar=("TRACE", "GEO"),
                    help="round9 456 F102-104 failing trace to reproduce the violated gate")
    ap.add_argument("--window", type=int, nargs=2, default=None,
                    help="per-frame window as source-frame range [F0 F1]")
    ap.add_argument("--object", default=None)
    ap.add_argument("--half-z", type=float, default=None)
    args = ap.parse_args()

    d, g1, frames, clear_mm, unloaded, moving = load_gates(
        args.trace, args.geometry, args.window, args.half_z)
    checks = dict(
        a_early_release_50mm=dict(passf=bool(g1["a_count"] == 0),
                                  fail_frames=g1["a_frames"],
                                  first=g1["a_first"],
                                  note="original support unloaded & object bottom "
                                       "clearance<50mm & transport/premature -> forbidden"),
        b_nocarry_40mm=dict(passf=bool(g1["b_count"] == 0),
                            fail_frames=g1["b_frames"],
                            first=g1["b_first"],
                            note="object bottom clearance<40mm & transport/premature "
                                 "-> carriage forbidden"),
        c_dispatch_pitch_18=dict(passf=bool(g1["c_count"] == 0),
                                 fail_frames=g1["c_frames"],
                                 first_exceed=g1["c_first"],
                                 issued_peak_deg=g1["c_issued_peak_deg"],
                                 env_deg=[12.0, 16.0, 18.0],
                                 note="final dispatch torso pitch any frame >[12,16,18] "
                                      "is a FAIL (keep or replan)"),
    )
    repro_res = None
    if args.repro:
        d2, g2, frames2, clear2, unload2, moving2 = load_gates(
            args.repro[0], args.repro[1], forced_half=args.half_z)
        repro_res = dict(
            considered="round9 456 F102-104 failing trace",
            a_count=g2["a_count"], a_frames_25=g2["a_frames"][:25],
            a_first=g2["a_first"],
            b_count=g2["b_count"], b_frames_25=g2["b_frames"][:25],
            b_first=g2["b_first"],
            clear_max_mm=g2["clear_max_mm"],
            gate_blocks=bool(g2["a_count"] > 0 or g2["b_count"] > 0),
            note="old runtime authorized transport while the object was dragged "
                 "(bottom clearance stayed <50mm) -> the gate correctly flags it, "
                 "reproducing the F102-104 failure",
        )

    window = args.window or (int(frames[0]), int(frames[-1]))
    pf = per_frame_table(d, frames, clear_mm, unloaded, moving, window)

    ok = bool(g1["a_count"] == 0 and g1["b_count"] == 0 and g1["c_count"] == 0)
    res = dict(ok=ok, checks=checks,
               repro_456_f102=repro_res,
               stats=dict(orig_support=g1["orig_support"],
                          clear_min_mm=g1["clear_min_mm"],
                          clear_max_mm=g1["clear_max_mm"],
                          unloaded_orig=g1["unloaded_orig_count"],
                          moving=g1["moving_count"],
                          transport_auth=g1["transport_auth_count"],
                          transport_prem=g1["transport_prem_count"]),
               scene_rearrange=dict(window=[int(window[0]), int(window[1])],
                                    per_frame=pf),
               notes="negative_checks round11: (a) 50mm no-carry vs ORIGINAL support, "
                     "(b) 40mm no-carry, (c) hard-envelope gate on final dispatch. "
                     "Repro with the round9 456 F102-104 failing trace proves the "
                     "gate blocks the violation; on the round11 candidate it must pass.")
    print(json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
