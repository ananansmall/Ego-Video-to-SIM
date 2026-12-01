#!/usr/bin/env python3
"""Round 5 closeout 3D rendering: four-view + robot-wrist FPV + source composition.

For each sample: copy the physics trace into the render directory (render_multicontact
verifies the trace's loaded_pair_sha256 against the pair), render, and write
render_provenance.json (renderer, source video, exact trace/pair hashes).
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
PY = "/home/linzhengan/miniconda3/envs/embodiedgen/bin/python"
FC = ROOT / "examples/r1_multicontact/runs/five-case-review"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sanitized_trace(src, dst):
    """Copy the trace minus object-dtype arrays (render_multicontact reads every
    field with allow_pickle=False — the round4 closeout's 'allowlisted copy')."""
    with np.load(src, allow_pickle=True) as data:
        fields = {}
        for k in data.files:
            arr = data[k]
            if arr.dtype.kind == "O":
                continue
            fields[k] = arr
    np.savez_compressed(dst, **fields)
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", nargs="+", required=True,
                        help="case=pair_dir=trace_dir=video[:label] entries, e.g. "
                             "456=round5/456/stage1-r1/pair=round5/456/stage2-v1/physics=examples/456483158.mp4")
    args = parser.parse_args()
    for entry in args.samples:
        case, pair_rel, trace_rel, video = entry.split("=", 3)
        pair = (FC / pair_rel).resolve()
        trace_dir = (FC / trace_rel).resolve()
        video_path = (ROOT / video).resolve()
        out = FC / "round5" / case / "closeout_3d"
        out.mkdir(parents=True, exist_ok=True)
        trace_src = trace_dir / "multicontact_trace.npz"
        trace_dst = out / "multicontact_trace.npz"
        sanitized_trace(trace_src, trace_dst)
        try:
            subprocess.run([PY, str(ROOT / "examples/r1_multicontact/render_multicontact.py"),
                            str(pair), str(out), "--source", str(video_path)],
                           check=True, cwd=str(ROOT))
        except subprocess.CalledProcessError as error:
            print(case, "render FAILED:", error)
            continue
        provenance = dict(
            case=case,
            renderer="examples/r1_multicontact/render_multicontact.py + render_source_and_sim.compose",
            source_video=str(video_path), source_video_sha256=sha(video_path),
            exact_trace=str(trace_src), exact_trace_sha256=sha(trace_src),
            pair_file=str(pair / "paired_targets.npz"), pair_sha256=sha(pair / "paired_targets.npz"),
            render_trace=str(trace_dst), render_trace_sha256=sha(trace_dst),
            outputs=["four_views.mp4", "robot_fpv.mp4", "source_and_sim.mp4"],
        )
        (out / "render_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print(case, "rendered ->", out)


if __name__ == "__main__":
    main()
