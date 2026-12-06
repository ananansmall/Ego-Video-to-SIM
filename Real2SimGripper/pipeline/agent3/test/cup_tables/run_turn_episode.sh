#!/usr/bin/env bash
# From the repository root, provide the prepared fixture and a new batch directory.
set -euo pipefail
fixture=${1:?front-rear cup fixture directory}
out=${2:?new batch directory}
: "${R1_PY:?set R1_PY to the pinned R1 interpreter with a matching Pinocchio binding}"
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
runner=pipeline/agent3/test/checks/execute_turn_pair.py
geom="$fixture/geometry.json"
"$R1_PY" pipeline/agent3/test/checks/check_replay_runtime.py pipeline/dependencies/requirements-r1-physics.txt >"$out/runtime.json"
"$R1_PY" pipeline/agent3/test/cup_tables/make_hand_observations.py "$fixture/hand_targets.npz" "$out/hand_landmarks.npz"
"$R1_PY" "$runner" "$geom" "$out/hand_landmarks.npz" "$out/baseline"
"$R1_PY" pipeline/agent4/a4_1/synthetic_turn_variant.py "$geom" "$out/hand_landmarks.npz" "$out/baseline" "$out/variant_hand.npz" --shift-mm 40 0
"$R1_PY" "$runner" "$geom" "$out/variant_hand.npz" "$out/variant"
for mode in baseline variant; do
  hand="$out/hand_landmarks.npz"
  if [[ $mode == variant ]]; then hand="$out/variant_hand.npz"; fi
  "$R1_PY" "$runner" "$geom" "$hand" "$out/${mode}_replay" --replay "$out/$mode/trace.npz"
done
