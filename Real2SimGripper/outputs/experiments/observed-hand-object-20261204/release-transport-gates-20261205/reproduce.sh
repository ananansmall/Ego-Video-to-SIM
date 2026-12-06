#!/usr/bin/env bash
set -euo pipefail
sample=${1:?chairbottle, hoi4d or hot3d}
out=${2:?fresh output directory}
export R1_PY=${R1_PY:?set Python with SAPIEN} PINK_PYTHON=${PINK_PYTHON:?set Python with Pink}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir "$out"
b=outputs/experiments/observed-hand-object-20261204
if [[ $sample == hot3d ]]; then
    bash "$b/release-rejoin-gaze-20261204/reproduce.sh" "$out" \
      --release-station-plan "$b/release-posture-20261205/fitted-station.json" \
      --reserve-passive-release-joints --replay-release-source-tail \
      --preserve-source-carry-geometry --local-source-carry-height
    exit
fi
extra=()
case "$sample" in
    chairbottle) package=inputs/frozen/chairbottle/package ;;
    hoi4d)
        package=outputs/experiments/agent4-1-20261203/placement/hoi4d/plus25/package
        extra=(--carry-slip-feedback --continuous-seat-ik) ;;
    *) exit 2 ;;
esac
mapfile -t common < <(python3 -c 'import json; print(*json.load(open("configs/mobile/mobile_suite.json"))["runner_args"], sep="\n")')
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$package" "$out/physics" \
    "${common[@]}" --config configs/mobile/mobile_physics_gates.json "${extra[@]}" --record-issued-drives
"$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$package" "$out/physics"
