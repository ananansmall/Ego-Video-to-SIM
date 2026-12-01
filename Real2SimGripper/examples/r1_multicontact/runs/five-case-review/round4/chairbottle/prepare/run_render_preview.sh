#!/usr/bin/env bash
# Chairbottle — reproduce the round3 archived input-preview 3D render from the
# exact route-b-592 package + source video (REPORT.md:116 row).
# --input-preview reads the archived R1 package directly; no Stage 0 trace.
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
  --package "$repo/examples/r1_multicontact/runs/contact-policy-20261117/chairbottle/route-b-592/package" \
  --video "/cto_studio/linzhengan/mano_ws/HaWoR/example/chairbottle.mp4" \
  --out "$out"
echo "chairbottle archived input preview -> $out"
