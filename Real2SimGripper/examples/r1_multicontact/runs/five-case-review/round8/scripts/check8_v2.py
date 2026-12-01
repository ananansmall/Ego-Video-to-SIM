#!/usr/bin/env python
"""Deterministic round8 gate checker v2 (five-case-review 456) - STRICT pair+physics.

Semantic fixes vs check8.py (round8 scripts/check8.py):
  1. NO "last-residue" guessing.  check8_v2 takes ONLY explicit paths:
       check8_v2.py --pair <pair_dir> --physics <physics_dir> [--stage0 <trace.npz>]
     It never auto-discovers a pair dir by globbing the tree, never falls back to a
     hardcoded round8/<sample>/round8-wf/pair, and never treats "old physics still in
     the tree next to an unrelated pair" as a result.  A missing pair/physics arg or a
     missing manifest/verdict is a FAIL gate ("runner_config"), never a silent reuse.
  2. loaded_pair must MATCH the accepted pair.  The bug this fixes: round8/456/round8-wf/
     physics/verdict.json + multicontact_trace.npz reported loaded_pair_sha256=422aaa8...
     while the pair file at round8/456/round8-wf/pair/paired_targets.npz is fdfe286...
     (v3 inventory 2026-11-23: all_aligned=false, and 422aaa no longer exists anywhere
     under five-case-review).  check8_v2 verifies the four-way identity:
       manifest.pair_sha256 == sha256(paired_targets.npz) == verdict.loaded_pair_sha256
                                   == trace.loaded_pair_sha256
     Any mismatch -> FAIL gate "loaded_pair_mismatch" whose detail LISTS all candidate
     hashes (this is the "when two candidates disagree, report the inconsistency" rule).
  3. Every FAIL reports, in its detail, the two candidate findings whenever two
     independent sources exist (e.g. verdict value vs trace value vs manifest vs file) so
     the orchestrator sees the disagreement instead of one silently preferred value.

Gates (identical thresholds to round8 scripts/check8.py):
  - hash_chain / loaded_pair_mismatch
  - seams_le50mm  (all corridor seams <=50mm, list every over-50 row; report F123->124 and F242->243)
  - out_of_window_stage0
  - bilateral_contact (>0)
  - lift_off (real lift: bottom clearance >=50mm AND hard_gates.lift_confirmed)
  - transport_confirmed (>0)
  - posture_gates (torso within [12,16,18]deg hard limits, joint limits, self-collision ==0)
  - open_after_bearing (load-bearing open on chair support, measured_open, withdrawal_clear)
  - settle_rest (rested, settle >=1.0s, span <=5mm)

Output: ONE line JSON {"rows":[{"sample","gate","verdict","detail"}], "allPassed":bool};
exit 0 iff all PASS else 1.  Internal errors -> single-line JSON FAIL (never a traceback).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
FC = REPO / "examples/r1_multicontact/runs/five-case-review"
STAGE0_DEFAULT = FC / "round4/456/stage0-firstpass-v1/stage0_trace.npz"
REST_Z = 0.7913262844085693          # round5/scripts/drop_test_456.json (A04 measured rest)
MIN_BOTTOM_CLEARANCE_MM = 50.0
SECONDS = 1.0
SPAN_MM = 5.0
SEAM_GATE_MM = 50.0
ACCEPTED_SAMPLE = "456"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as s:
        for chunk in iter(lambda: s.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def emit(rows, passed):
    print(json.dumps(dict(rows=rows, allPassed=passed), ensure_ascii=False), flush=True)


def main(argv):
    ap = argparse.ArgumentParser(prog="check8_v2.py")
    ap.add_argument("--pair", required=True, help="ACCEPTED pair dir (inventory-confirmed), holds paired_targets.npz + agile_pair_manifest.json")
    ap.add_argument("--physics", required=True, help="ACCEPTED physics dir (fresh stage-2 output), holds verdict.json + multicontact_trace.npz")
    ap.add_argument("--stage0", default=str(STAGE0_DEFAULT), help="frozen stage-0 trace for out-of-window/hash checks")
    args = ap.parse_args(argv[1:])

    pair_dir = Path(args.pair).resolve()
    phys_dir = Path(args.physics).resolve()
    stage0_path = Path(args.stage0).resolve()
    sample = ACCEPTED_SAMPLE
    rows = []

    def gate(name, ok, detail):
        rows.append(dict(sample=sample, gate=name, verdict="PASS" if ok else "FAIL", detail=detail))

    # ---- runner_config: strict acceptance, never guess ----
    pair_npz = pair_dir / "paired_targets.npz"
    man_path = pair_dir / "agile_pair_manifest.json"
    vpath = phys_dir / "verdict.json"
    trace_path = phys_dir / "multicontact_trace.npz"
    missing = []
    if not pair_npz.is_file():
        missing.append(f"pair_npz({pair_npz})")
    if not man_path.is_file():
        missing.append(f"manifest({man_path})")
    if not vpath.is_file():
        missing.append(f"verdict({vpath})")
    if not trace_path.is_file():
        missing.append(f"trace({trace_path})")
    if missing:
        gate("runner_config", False,
             f"explicit --pair/--physics paths missing files: {', '.join(missing)}; "
             f"refusing to guess/last-residue; pair={pair_dir} physics={phys_dir}")
        emit(rows, False)
        return 1

    file_sha = sha256(pair_npz)
    man = json.loads(man_path.read_text())
    verdict = json.loads(vpath.read_text())
    trace = np.load(trace_path, allow_pickle=False)
    trace_loaded = str(trace["loaded_pair_sha256"])
    verdict_loaded = verdict.get("loaded_pair_sha256")
    man_pair = man.get("pair_sha256")
    man_stage0 = man.get("stage0_sha256")
    stage0_sha = sha256(stage0_path)

    # ---- 1 loaded_pair must equal the accepted pair (four-way identity) ----
    load_ok = (man_pair == file_sha and verdict_loaded == file_sha and trace_loaded == file_sha)
    cand = (f"manifest={str(man_pair)[:16]} file={file_sha[:16]} "
            f"verdict_loaded={str(verdict_loaded)[:16]} trace_loaded={trace_loaded[:16]}")
    gate("loaded_pair_mismatch", load_ok,
         f"accepted pair {pair_dir}: " + cand +
         (" [ALL ALIGNED]" if load_ok else " [CANDIDATES DISAGREE -> physics is stale/foreign to this pair, reject]"))

    # ---- 2 hash chain (manifest & stage0) ----
    chain_ok = (man_pair == file_sha and man_stage0 == stage0_sha)
    gate("hash_chain", chain_ok,
         f"manifest_pair={str(man_pair)[:16]} file={file_sha[:16]} "
         f"manifest_stage0={str(man_stage0)[:16]} stage0_file={stage0_sha[:16]} "
         f"stage0_missing={not stage0_path.is_file()}")

    # ---- 3 seams (all corridor seams <=50mm; list every over-50; report F123->124, F242->243) ----
    t = np.load(pair_npz, allow_pickle=False)
    frames = np.asarray(t["src_frames"], int)
    pad = np.asarray(t["T_world_pad"], float)
    obj = np.asarray(t["T_world_object"], float)
    grip = np.asarray(t["grip"], float)
    steps = np.linalg.norm(np.diff(pad[:, :3, 3], axis=0), axis=1) * 1000.0
    fmap = {int(f): i for i, f in enumerate(frames)}
    covered = np.zeros(len(frames), bool)
    spans = []
    for w in man.get("windows", []):
        a, b = w.get("source_frames", [10 ** 9, 10 ** 9 - 2])
        e = w.get("extended_frames", [a, b])
        covered |= (frames >= e[0]) & (frames <= e[1])
        spans.append((int(e[0]), int(e[1])))
    lo = min(s[0] for s in spans) if spans else int(frames[0])
    hi = max(s[1] for s in spans) if spans else int(frames[-1])
    in_span = (frames[:-1] >= lo) & (frames[:-1] <= hi)
    over = [(int(frames[k]), round(float(steps[k]), 2)) for k in np.flatnonzero(in_span & (steps > SEAM_GATE_MM))]
    seam_pairs = {int(frames[k]): round(float(steps[k]), 2) for k in np.flatnonzero(in_span)}
    f123 = seam_pairs.get(123)
    f242 = seam_pairs.get(242)
    detail = (f"corridor span F{lo}->F{hi + 1}; max {round(float(steps[in_span].max()), 2)}mm; "
              f"F123->124={f123}mm F242->243={f242}mm; over-50 list: {over if over else 'none'}")
    out_over = [(int(frames[k]), round(float(steps[k]), 2))
                for k in np.flatnonzero(~in_span & (steps > SEAM_GATE_MM))]
    if out_over:
        detail += f"; frozen-Stage-0 outside steps >50mm (report-only): {out_over[:5]}"
    gate("seams_le50mm", not over, detail)

    # ---- 4 out-of-window equality vs frozen Stage 0 ----
    outside = ~covered
    s0 = np.load(stage0_path, allow_pickle=False)
    s0m = {int(f): i for i, f in enumerate(np.asarray(s0["src_frames"], int))}
    diffs = {}
    for key in ("T_world_pad", "T_world_object", "grip"):
        a = np.asarray(t[key])[outside]
        idx = np.asarray([s0m[int(f)] for f in frames[outside]], int)
        b = np.asarray(s0[key])[idx]
        if not np.array_equal(a, np.asarray(b).astype(a.dtype)):
            diff_rows = np.flatnonzero(np.any(a != np.asarray(b).astype(a.dtype), axis=tuple(range(1, a.ndim))))
            diffs[key] = int(diff_rows.size)
    gate("out_of_window_stage0", not diffs,
         f"{int(outside.sum())} outside rows element-equal to Stage 0" +
         ("" if not diffs else f"; unequal rows per key: {diffs}"))

    # ---- 5..9 physics gates ----
    hg = verdict.get("hard_gates", {})
    bil = verdict.get("bilateral_contact_frames", 0)
    tr_bil_subs = np.asarray(trace["bilateral_substeps"]) if "bilateral_substeps" in trace.files else None
    gate("bilateral_contact", bil > 0,
         f"verdict bilateral_contact_frames={bil}; "
         f"trace bilateral_substeps>0 rows={int((tr_bil_subs > 0).sum()) if tr_bil_subs is not None else 'n/a'}")

    act = np.asarray(trace["actual_object"], float)
    clearance = round(float((act[:, 2, 3] - REST_Z).max() * 1000.0), 1)
    lift_ok = (clearance >= MIN_BOTTOM_CLEARANCE_MM and bool(hg.get("lift_confirmed")))
    gate("lift_off", lift_ok,
         f"max bottom rise above rest {clearance}mm (>= {MIN_BOTTOM_CLEARANCE_MM}); "
         f"verdict hard_gates.lift_confirmed={hg.get('lift_confirmed')} "
         f"trace obj_z_max-frames... clearance computed from trace actual_object; "
         f"verdict.trace candidates:{clearance}mm@rest_z")

    tr_c = verdict.get("transport_confirmed_rows", 0)
    tr_c_trace = int(np.asarray(trace["transport_confirmed_rows"]).sum()) if "transport_confirmed_rows" in trace.files else "n/a"
    gate("transport_confirmed", tr_c > 0,
         f"verdict transport_confirmed_rows={tr_c}; trace candidate={tr_c_trace}")

    posture_ok = (bool(hg.get("torso_pitch_within_hard_limits")) and bool(hg.get("joint_limits_ok"))
                  and int(hg.get("self_collision_gate_frames", -1)) == 0)
    gate("posture_gates", posture_ok,
         f"verdict torso max {hg.get('torso_pitch_actual_max_deg')} vs hard limit {hg.get('torso_pitch_limit_deg')} "
         f"(hard boundaries [12,16,18]deg ABSOLUTE); joint_margin_min {hg.get('joint_margin_min_deg')}deg@F{hg.get('joint_margin_min_source_frame')}; "
         f"verdict self_collision_gate_frames={hg.get('self_collision_gate_frames')}; "
         f"verdict robot_self_collision_frames={verdict.get('robot_self_collision_frames')}(report) "
         f"robot_support_collision_frames={verdict.get('robot_support_collision_frames')}(report)")

    rel_frames = verdict.get("release_event_source_frames", [])
    tr_sid = np.asarray(t["support_ids"]).astype(str)
    rel_support = [str(tr_sid[int(np.searchsorted(frames, f))]) for f in rel_frames
                   if int(np.searchsorted(frames, f)) < len(frames)]
    open_ok = (len(rel_frames) >= 1 and all(s == "chair" for s in rel_support)
               and hg.get("release_required_load_bearing", False) is not False
               and len(verdict.get("measured_open_source_frames", [])) >= 1
               and len(verdict.get("withdrawal_clear_source_frames", [])) >= 1)
    gate("open_after_bearing", open_ok,
         f"verdict release_event_source_frames={rel_frames} (support={rel_support}, target=chair); "
         f"measured_open={verdict.get('measured_open_source_frames')}; "
         f"withdrawal_clear first={verdict.get('withdrawal_clear_source_frames', [])[:1]}")

    recs = verdict.get("released_rest_records", []) or []
    good = [r for r in recs if r.get("rested") and float(r.get("settle_source_seconds", 0)) >= SECONDS
            and float(r.get("position_span_mm", 1e9)) <= SPAN_MM]
    gate("settle_rest", len(good) >= 1,
         "; ".join(f"F{r.get('release_source_frame')}: span {r.get('position_span_mm')}mm/"
                   f"{r.get('settle_source_seconds')}s rested={r.get('rested')}" for r in recs) or "no rest records")

    all_passed = all(r["verdict"] == "PASS" for r in rows)
    emit(rows, all_passed)
    return 0 if all_passed else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # never a bare traceback: single-line JSON FAIL
        emit([dict(sample=ACCEPTED_SAMPLE, gate="runner_error", verdict="FAIL",
                   detail=f"{type(e).__name__}: {e}")], False)
        sys.exit(1)
