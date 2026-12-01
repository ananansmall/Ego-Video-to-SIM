#!/usr/bin/env bash
# HOT3D 002078 — reproduce the round3 archived input-preview 3D render from the
# exact frozen v6 package + source video (REPORT.md:114 row and commands.txt).
# This is the renderer one-liner that does NOT need a Stage 0 trace
# (--input-preview reads the archived R1 package directly).
#
# Stage 0 freeze is NOT produced by this script (no frozen Stage 0 trace exists
# for 002078 yet — see inputs.json and world_registration.json); this script only
# verifies the wiring of video + v6 package through the shared renderer.
#
# usage: R1_PY=... run_render_preview.sh <out-dir>
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../../../../../.." && pwd)"   # Real2SimGripper
py="${R1_PY:-/home/linzhengan/miniconda3/envs/embodiedgen/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
out="${1:?usage: run_render_preview.sh <out-dir>}"
mkdir -p "$out"
"$py" "$repo/scripts/stage0_render.py" --stage 0 --input-preview \
  --package "$repo/examples/r1_multicontact/runs/five-case-review/round2/regression-hot3d/pair-002078-v6" \
  --video "$repo/examples/r1_multicontact/runs/five-case-review/round2/regression-hot3d/hot3d_002078_214camera.mp4" \
  --out "$out"
echo "hot3d 002078 archived input preview -> $out"
