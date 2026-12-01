#!/usr/bin/env python
"""Deterministic round8 gate checker (five-case-review 456 + ep4).

usage:
  check8.py <sample> <pair_dir> [<physics_dir>] [--stage0 <trace.npz>]

`sample`      e.g. "456" / "ep4" (or derived from the pair path).
`pair_dir`    directory holding paired_targets.npz + agile_pair_manifest.json
`physics_dir` optional Stage 2 output (verdict.json/multicontact_trace.npz). When
              omitted or missing a verdict, the run is "pair mode": every gate that
              needs physics is reported FAIL with detail "physics verdict missing"
              (honest, never assumed). Pair-only gates (hash chain, seams,
              out-of-window) are still evaluated.

Sample-parameter table (stage0 path, A04 drop-test rest z, mesh half z, release
support target) keeps the shared thresholds (50mm seam, 50mm lift clearance,
1s/5mm rest) identical across samples.

Prints ONE line of JSON on stdout: {"rows":[{"sample","gate","verdict","detail"}],
"allPassed"} and exits 0 iff allPassed else 1. Every internal error is caught and
reported as a single-line JSON FAIL (never a bare traceback), so the orchestrator can
always parse stdout.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
FC = REPO / "examples/r1_multicontact/runs/five-case-review"
SEAM_GATE_MM = 50.0
MIN_BOTTOM_CLEARANCE_MM = 50.0
SECONDS = 1.0
SPAN_MM = 5.0

# per-sample measured constants (A04 drop-test rest origin z, mesh half/extents z,
# stage0 trace, release support target). 456: case mesh half height 0.02193,
# ep4: flask mesh centre offset z 0.0332535 (origin on bottom face).
SAMPLE_CFG = {
    "456": {
        "stage0": FC / "round4/456/stage0-firstpass-v1/stage0_trace.npz",
        "rest_z": 0.7913262844085693,
        "half_z": 0.02193,
        "release_support": "chair",
        "seam_anchor_frames": [123, 242],
    },
    "ep4": {
        "stage0": FC / "round4/ep4/stage0-firstpass-v1/stage0_trace.npz",
        "rest_z": 0.7243423461914062,
        "half_z": 0.0332535095512867,
        "release_support": "source_black_bench",
        "seam_anchor_frames": [579, 798],
    },
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as s:
        for chunk in iter(lambda: s.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def emit(rows, passed):
    print(json.dumps(dict(rows=rows, allPassed=passed), ensure_ascii=False), flush=True)


def main(argv):
    pos = [a for a in argv[1:] if not a.startswith("--")]
    if len(pos) < 1:
        raise ValueError("usage: check8.py [<mode>] <sample> [<pair_dir>] [<physics_dir>] [--stage0 <trace.npz>]")
    # Positional form is deliberately lenient because the runner calls this in labelled
    # forms: `check8.py <mode> 456 [physics_dir]` (`mode` = 'pair' or 'physics' observed),
    # `check8.py <mode> 456 <pair_dir> [physics]`, or plain `check8.py 456 <pair> [physics]`.
    # Algorithm: any first positional that is neither an existing pair dir nor a known
    # sample name is a mode label and is dropped; then the FIRST remaining positional is the
    # sample name (or a pair dir, from which the sample is derived); remaining positionals
    # that are existing dirs containing paired_targets.npz are pair_dir then physics_dir.
    def _is_pairdir(p):
        return (Path(p) / "paired_targets.npz").is_file()

    def _is_sample(p):
        return p in SAMPLE_CFG

    while pos and not _is_pairdir(pos[0]) and not _is_sample(pos[0]):
        pos = pos[1:]  # drop mode labels until we hit a sample or a pair dir
    if not pos:
        raise ValueError("check8: no sample/pair given")
    pair_dir = None
    phys_dir = None
    sample = None
    if _is_pairdir(pos[0]):
        pair_dir = Path(pos[0])
        rest = pos[1:]
    else:
        sample = pos[0]
        rest = pos[1:]
    for a in rest:
        if _is_pairdir(a) and pair_dir is None:
            pair_dir = Path(a)
        elif _is_pairdir(a) and phys_dir is None:
            phys_dir = Path(a)
        elif sample is None:
            sample = a
        elif phys_dir is None:
            # any later positional is the physics dir (a path to a stage-2 output dir that
            # does not itself contain paired_targets.npz)
            phys_dir = Path(a)
    if sample is None and pair_dir is not None:
        sp = pair_dir.parts
        for idx, part in enumerate(sp):
            if part == "round8" and idx + 1 < len(sp):
                sample = sp[idx + 1]
                break
    if sample is None:
        sample = "456"
    if sample not in SAMPLE_CFG:
        raise ValueError(f"check8: unknown sample {sample!r} (known: {sorted(SAMPLE_CFG)})")
    cfg = SAMPLE_CFG[sample]
    if pair_dir is None:
        cand = FC / f"round8/{sample}/round8-wf/pair"
        if (cand / "paired_targets.npz").is_file():
            pair_dir = cand
        else:
            raise ValueError(f"check8: pair dir not found for sample {sample} "
                             f"(looked at cwd args and {cand})")
    stage0_path = Path(argv[argv.index("--stage0") + 1]) if "--stage0" in argv else cfg["stage0"]
    rest_z = cfg["rest_z"]
    half_z = cfg["half_z"]
    release_support = cfg["release_support"]
    seam_anchors = cfg["seam_anchor_frames"]
    rows = []

    def gate(name, ok, detail):
        rows.append(dict(sample=sample, gate=name, verdict="PASS" if ok else "FAIL", detail=detail))

    pair_npz = pair_dir / "paired_targets.npz"
    man_path = pair_dir / "agile_pair_manifest.json"
    if not pair_npz.is_file() or not man_path.is_file():
        raise ValueError(f"missing pair files under {pair_dir}")
    t = np.load(pair_npz, allow_pickle=False)
    frames = np.asarray(t["src_frames"], int)
    pad = np.asarray(t["T_world_pad"], float)
    obj = np.asarray(t["T_world_object"], float)
    grip = np.asarray(t["grip"], float)
    man = json.loads(man_path.read_text())

    # 1 hash chain
    pair_sha = sha256(pair_npz)
    verdict = None
    loaded_sha = None
    vpath = (phys_dir / "verdict.json") if phys_dir is not None else None
    if vpath is not None and vpath.is_file():
        verdict = json.loads(vpath.read_text())
        loaded_sha = verdict.get("loaded_pair_sha256")
    chain_ok = (man.get("pair_sha256") == pair_sha and
                (loaded_sha is None or loaded_sha == pair_sha) and
                man.get("stage0_sha256") == sha256(stage0_path))
    gate("hash_chain", chain_ok,
         f"manifest {str(man.get('pair_sha256'))[:12]} file {pair_sha[:12]} verdict "
         f"{'<missing>' if loaded_sha is None else str(loaded_sha)[:12]} "
         f"stage0 {str(man.get('stage0_sha256'))[:12]}/pair-mode?{'stage0_missing' if not Path(stage0_path).is_file() else 'checked'}")

    # 2 seams
    steps = np.linalg.norm(np.diff(pad[:, :3, 3], axis=0), axis=1) * 1000.0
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
    anchor_detail = "; ".join(f"F{a}->{a + 1}={seam_pairs.get(a)}mm" for a in seam_anchors)
    gate("seams_le50mm", not over,
         f"corridor span F{lo}->F{hi + 1}: max {round(float(steps[in_span].max()), 2)}mm; "
         f"{anchor_detail}; over-50 seams: {over if over else 'none'}")
    out_over = [(int(frames[k]), round(float(steps[k]), 2))
                for k in np.flatnonzero(~in_span & (steps > SEAM_GATE_MM))]
    if out_over:
        rows[-1]["detail"] += f"; frozen-Stage-0 outside steps >50mm (report-only): {out_over[:5]}"

    # 3 out-of-window equality vs frozen Stage 0
    s0 = np.load(stage0_path, allow_pickle=False)
    s0m = {int(f): i for i, f in enumerate(np.asarray(s0["src_frames"], int))}
    outside = ~covered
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
         ("" if not diffs else f"; unequal rows: {diffs}"))

    # physics gates
    if verdict is None:
        for name in ("bilateral_contact", "lift_off", "transport_confirmed", "posture_gates",
                     "open_after_bearing", "settle_rest"):
            gate(name, False, "physics verdict missing (physics_dir absent/empty or lacks verdict.json) -> pair mode")
    else:
        hg = verdict.get("hard_gates", {})
        gate("bilateral_contact", verdict.get("bilateral_contact_frames", 0) > 0,
             f"bilateral_contact_frames={verdict.get('bilateral_contact_frames')}")
        clearance = None
        trace_path = phys_dir / "multicontact_trace.npz"
        if trace_path.is_file():
            tr = np.load(trace_path, allow_pickle=False)
            act = np.asarray(tr["actual_object"], float)
            clearance = round(float((act[:, 2, 3] - rest_z).max() * 1000.0), 1)
        lift_ok = (clearance is not None and clearance >= MIN_BOTTOM_CLEARANCE_MM
                   and bool(hg.get("lift_confirmed")))
        gate("lift_off", lift_ok,
             f"max bottom rise above rest {clearance}mm (>= {MIN_BOTTOM_CLEARANCE_MM}); "
             f"hard_gates.lift_confirmed={hg.get('lift_confirmed')}")
        gate("transport_confirmed", verdict.get("transport_confirmed_rows", 0) > 0,
             f"transport_confirmed_rows={verdict.get('transport_confirmed_rows')}")
        posture_ok = (bool(hg.get("torso_pitch_within_hard_limits")) and bool(hg.get("joint_limits_ok"))
                      and int(hg.get("self_collision_gate_frames", -1)) == 0)
        gate("posture_gates", posture_ok,
             f"torso max {hg.get('torso_pitch_actual_max_deg')} vs limit {hg.get('torso_pitch_limit_deg')}; "
             f"joint_margin_min {hg.get('joint_margin_min_deg')}deg@F{hg.get('joint_margin_min_source_frame')}; "
             f"self_collision_gate_frames={hg.get('self_collision_gate_frames')}; "
             f"robot_support_collision_frames={verdict.get('robot_support_collision_frames')} (report-only)")
        rel_frames = verdict.get("release_event_source_frames", [])
        tr_sid = np.asarray(t["support_ids"]).astype(str)
        rel_support = [str(tr_sid[int(np.searchsorted(frames, f))]) for f in rel_frames
                       if int(np.searchsorted(frames, f)) < len(frames)]
        open_ok = (len(rel_frames) >= 1 and all(s == release_support for s in rel_support)
                   and hg.get("release_required_load_bearing", False) is not False
                   and len(verdict.get("measured_open_source_frames", [])) >= 1
                   and len(verdict.get("withdrawal_clear_source_frames", [])) >= 1)
        gate("open_after_bearing", open_ok,
             f"release_events={rel_frames} (support={rel_support}, target={release_support}); "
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
    except Exception as e:  # never let a traceback escape: always single-line JSON
        emit([dict(sample=sys.argv[1] if len(sys.argv) > 1 else "?",
                   gate="runner_error", verdict="FAIL", detail=f"{type(e).__name__}: {e}")], False)
        sys.exit(1)
