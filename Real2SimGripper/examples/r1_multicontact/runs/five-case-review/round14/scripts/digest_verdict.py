#!/usr/bin/env python3
"""Deterministic verdict+reach digest for the round14 five-sample gate.

Usage: digest_verdict.py <out_dir> <pair_dir>
  out_dir   dir containing verdict.json + multicontact_trace.npz
  pair_dir  dir containing paired_targets.npz (+ geometry.json)

Emits a single-line JSON with the frozen-round14 gate fields. Zero/absent fields
are reported honestly (0, null) — never fabricated.
"""
import json
import sys
from pathlib import Path

import numpy as np

out_dir = Path(sys.argv[1])
pair_dir = Path(sys.argv[2])

result = {
    "sample": None,
    "run_dir": str(out_dir),
    "pair_dir": str(pair_dir),
    "trace_exists": False,
    "verdict_exists": False,
    "bilateral_contact_frames": None,
    "transport_confirmed_rows": None,
    "fixed_stance_resolve_rows": None,
    "branch_transplants": None,
    "premature_transport_frames": None,
    "transport_lock_frames": None,
    "torso_actual_max_deg": None,
    "torso_within_hard_limits": None,
    "max_pair_translation_error_m": None,
    "pad_hold_window_actual_mm": None,   # {min,p50,max,n}
    "pad_hold_window_cmd_mm": None,
    "base_world_at_hold_start": None,
}

trace_p = out_dir / "multicontact_trace.npz"
verdict_p = out_dir / "verdict.json"
if verdict_p.exists():
    v = json.load(open(verdict_p))
    result["verdict_exists"] = True
    for k in ("bilateral_contact_frames", "transport_confirmed_rows",
              "fixed_stance_resolve_rows", "branch_transplants",
              "premature_transport_frames", "transport_lock_frames",
              "max_pair_translation_error_m"):
        result[k] = v.get(k)
    hg = v.get("hard_gates", {})
    result["torso_actual_max_deg"] = hg.get("torso_pitch_actual_max_deg")
    result["torso_within_hard_limits"] = hg.get("torso_pitch_within_hard_limits")

if trace_p.exists():
    d = np.load(trace_p, allow_pickle=True)
    result["trace_exists"] = True
    sf = np.asarray(d["source_frames"])
    act = d["actual_pad"]
    cmd = d["command_pad_fk"] if "command_pad_fk" in d.files else None
    pair = np.load(pair_dir / "paired_targets.npz", allow_pickle=False)
    pf = np.asarray(pair["src_frames"])
    ppad = pair["T_world_pad"]
    # hold rows = lock rows union (acquire/transport) if present, else all rows
    mask = np.zeros(len(sf), bool)
    for k in ("acquire_lock_rows", "transport_lock_rows"):
        if k in d.files:
            mask |= np.asarray(d[k]).astype(bool)
    if not mask.any():
        mask[:] = True
    idx = np.flatnonzero(mask)
    tj = np.searchsorted(pf, sf[idx])
    tj = np.clip(tj, 0, len(ppad) - 1)
    act_dist = np.linalg.norm(act[idx][:, :3, 3] - ppad[tj][:, :3, 3], axis=1) * 1000.0
    result["pad_hold_window_actual_mm"] = {
        "min": float(np.min(act_dist)), "p50": float(np.median(act_dist)),
        "max": float(np.max(act_dist)), "n": int(len(idx))}
    if cmd is not None:
        cdist = np.linalg.norm(cmd[idx][:, :3, 3] - ppad[tj][:, :3, 3], axis=1) * 1000.0
        result["pad_hold_window_cmd_mm"] = {
            "min": float(np.min(cdist)), "p50": float(np.median(cdist)),
            "max": float(np.max(cdist)), "n": int(len(idx))}
    bw = d["base_world_se2"] if "base_world_se2" in d.files else None
    if bw is not None and len(idx):
        result["base_world_at_hold_start"] = np.round(bw[idx[0]], 4).tolist()

# find object ids, sample hint from pair geometry
for f in ("geometry.json", "agile_pair_manifest.json"):
    g = pair_dir / f
    if g.exists() and result["sample"] is None:
        try:
            gj = json.load(open(g))
            objs = list(gj.get("objects", {}).keys())
            result["sample"] = objs[0] if objs else g.parent.name
        except Exception:
            pass

print(json.dumps(result, ensure_ascii=False, default=str))
