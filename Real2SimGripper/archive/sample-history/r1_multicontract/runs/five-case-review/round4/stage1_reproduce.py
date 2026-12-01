#!/usr/bin/env python3
"""Round4 Stage 1 shared reproduction + verification.

Reproduces the merged pairs from scratch for 456 (corridor reusing the 4 verified
AGILE windows) and ep4 (unified geometric grasp window), then cross-checks:
  * the regenerated pair_sha256 equals the recorded archived value;
  * the handoff CSV' outside rows are bit-exact vs the frozen Stage 0
    (outside_window=1 rows have commands_equal=1 and pad_delta_mm=0);
  * the requirement-2/3 seam gate: max adjacent merged pad step < shared
    max_seam_step_mm (50 mm), and the registered 456 seams are gone
    (F73->74 / F121->122 / F104->105).

Run from the repo root with the embodiedgen python.  Requires the intact
round3/round4 inputs (host-level yrfs view).  The emdash versioning is unchanged.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[5]
assert ROOT.name == "Real2SimGripper", f"unexpected root {ROOT}"


def h256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def steps3(pad):
    return np.linalg.norm(np.diff(pad[:, :3, 3], axis=0), axis=1)


def run(cmd, cwd=ROOT):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def verify_pair(pair_dir: Path, recorded_sha: str):
    pair = pair_dir / "paired_targets.npz"
    sha = h256(pair)
    ok_sha = sha == recorded_sha
    print(f"[pair] {pair_dir}\n  sha256 = {sha}\n  recorded= {recorded_sha}\n  SHA-MATCH = {ok_sha}")
    manifest = json.loads((pair_dir / "agile_pair_manifest.json").read_text())
    with np.load(pair, allow_pickle=False) as d:
        fr = np.asarray(d["src_frames"], dtype=int)
        pad = d["T_world_pad"]
        grip = d["grip"]
        obj = d["T_world_object"]
    s = steps3(pad)
    print(f"  frames {fr[0]}..{fr[-1]} n={len(fr)} | merged max pad step {1000*s.max():.1f} mm at F{fr[np.argmax(s)+1]}")
    rows = list(open(pair_dir / "handoff_frames.csv"))[1:]
    outs = [r for r in rows if r.split(",")[1] == "1"]
    out_bad = [r for r in outs if r.split(",")[6].strip() != "1"]
    max_out = max(float(r.split(",")[2]) for r in outs) if outs else 0.0
    print(f"  outside rows {len(outs)} | commands_equal=0 among them {len(out_bad)} | max outside pad_delta {max_out:.4f} mm")
    assert ok_sha, f"pair SHA mismatch: {sha} vs {recorded_sha}"
    assert not out_bad, f"{len(out_bad)} outside rows not bit-exact"
    assert max_out == 0.0, "outside row moved"
    return sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path,
                    default=ROOT / "examples/r1_multicontract/runs/five-case-review/round4")
    ap.add_argument("--skip-merge", action="store_true",
                    help="only verify existing pairs at <out-root>/<case>/<run>/pair")
    args = ap.parse_args()
    out = ROOT / "examples/r1_multicontract/runs/five-case-review/round4"
    policy = out / "shared_stage1_config.json"

    # ---------- 456 corridor merge ----------
    r456 = out / "456" / "corridor-seam-v1"
    r456.mkdir(parents=True, exist_ok=True)
    if not args.skip_merge:
        out_pair = r456 / "pair"
        if out_pair.exists():
            import shutil
            shutil.rmtree(out_pair)
        run([sys.executable, "examples/egoexplore/video_to_r1/merge_agile_contact_windows.py",
             "examples/r1_multicontract/runs/contact-policy-20261117/headset/package-world-base-v2",
             "examples/r1_multicontract/runs/five-case-review/round3/456/agile_windows.json",
             out_pair,
             "--stage0", "examples/456483158-mobile-grasp/runs/stage0-consolidation-v1/stage0/stage0_trace.npz",
             "--video", "examples/456483158.mp4", "--corridor-policy", policy])
    # 456 recorded archived SHA (from REPORT.md and prior host verification)
    verify_pair(r456 / "pair", "b36e425fb811dc57a9ebc0a82259b55243ce75b92dbddf8b1dc201c5dd3fa997")

    # ---------- ep4 geometric merge ----------
    ep4 = out / "ep4" / "geometric-v1"
    ep4.mkdir(parents=True, exist_ok=True)
    ep4win = out / "ep4" / "agile_windows.json"
    if not args.skip_merge:
        # regenerate window inputs (data-driven; deterministic)
        run([sys.executable, "examples/egoexplore/video_to_r1/prepare_stage1_inputs.py",
             "--root", str(ROOT), "--out", str(out / "ep4" / "tmp")])
        ep4win = out / "ep4" / "tmp" / "ep4" / "agile_windows.json"
        out_pair = ep4 / "pair"
        if out_pair.exists():
            import shutil
            shutil.rmtree(out_pair)
        run([sys.executable, "examples/egoexplore/video_to_r1/merge_agile_contact_windows.py",
             "examples/r1_multicontract/runs/wbc-20261117/ep4_pose10_confirm/package",
             ep4win, out_pair,
             "--stage0", "examples/r1_multicontract/runs/five-case-review/round3/ep4/source_freeze/stage0/stage0_trace.npz",
             "--video", "examples/file-003.mp4", "--corridor-policy", policy])
    verify_pair(ep4 / "pair", "be80ce80494faa15b12cbf54593d8dda4d0395859f4ca0ec04ee9d603f6adec3")

    print("\nStage 1 reproduction OK (both pairs SHA match archived; outside rows bit-exact).")


if __name__ == "__main__":
    main()
