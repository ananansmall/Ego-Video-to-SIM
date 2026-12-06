#!/usr/bin/env bash
set -euo pipefail
: "${R1_PY:?set R1_PY to the R1 interpreter}" "${PINK_PYTHON:?set PINK_PYTHON to the Pink interpreter}"
out=${1:?fresh replay directory}
if [[ -e $out ]]; then
  printf 'Output directory already exists: %s\n' "$out" >&2
  exit 1
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PINK_PYTHON
f=inputs/frozen/456
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$f/package" "$out"   --contact-policy --speed 0.5 --no-second-pass --carry-path source --settled-release   --measured-lock-rejoin --pink-acquire-ik --no-head-ik --config configs/mobile/mobile_physics_gates.json   --record-issued-drives
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$f/package" "$out"   --source "$f/456483158.mp4" --stage0 "$f/stage0_trace.npz"
