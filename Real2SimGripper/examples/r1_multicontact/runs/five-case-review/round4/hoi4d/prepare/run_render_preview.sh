#!/usr/bin/env bash
# HOI4D carton — reproduce the round3 archived input-preview 3D render from the
# exact extended-long package + source video (REPORT.md:115 row).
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
  --package "$repo/examples/r1_multicontact/runs/five-case-review/round2/regression-hoi4d/package-extended-long" \
  --video "/cto_studio/linzhengan/dataset/hoi4d/mp4/ZY20210800001_H1_C5_N15_S57_s03_T1.mp4" \
  --out "$out"
echo "hoi4d carton archived input preview -> $out"
