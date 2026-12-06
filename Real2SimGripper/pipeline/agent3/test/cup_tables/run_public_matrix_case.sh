#!/usr/bin/env bash
set -euo pipefail
: "${R1_PY:?set R1_PY to the R1 interpreter}" "${PINK_PYTHON:?set PINK_PYTHON to the Pink interpreter}"
out=${1:?new case output directory}
spacing=${2:?table spacing in metres}
height=${3:?rear tabletop height change in metres}
fixture=pipeline/agent3/test/cup_tables
if [[ -e $out ]]; then
  printf 'Output directory already exists: %s\n' "$out" >&2
  exit 1
fi
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PINK_PYTHON
PYTHONPATH="${R1_FIXTURE_PYTHONPATH:-${PYTHONPATH:-}}" "$R1_PY"   "$fixture/widen_fixture.py" "$fixture" "$out/fixture"   --table-spacing-m "$spacing" --rear-height-delta-m "$height"
"$R1_PY" pipeline/agent3/test/checks/cup_r1_prepare.py   "$out/fixture" "$out/package" > "$out/package_receipt.json"
"$R1_PY" -u pipeline/agent3/stage2/replay_multicontact.py "$out/package" "$out/physics"   --contact-policy --speed .5 --no-second-pass --carry-path source --follow-base-route   --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik   --record-issued-drives --config configs/mobile/mobile_physics_gates.json > "$out/physics.log" 2>&1
"$R1_PY" "$fixture/show_public_turn.py" "$out/package" "$out/physics" --metrics-only
