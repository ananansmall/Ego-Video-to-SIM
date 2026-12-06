#!/usr/bin/env bash
# Package and read back control-rate episodes, then compare independent physics executions.
set -euo pipefail
fixture=${1:?fixture directory}
out=${2:?completed physics batch}
: "${R1_PY:?set R1_PY to the R1 interpreter}"
for mode in baseline variant; do
  hand="$out/hand_landmarks.npz"
  if [[ $mode == variant ]]; then hand="$out/variant_hand.npz"; fi
  for run in "$mode" "${mode}_replay"; do
    args=("$out/$run" "$fixture/geometry.json" "$hand" "$out/$run/episode.hdf5")
    "$R1_PY" pipeline/agent5/test/robotwin/synthetic_turn_episode.py build "${args[@]}"
    "$R1_PY" pipeline/agent5/test/robotwin/synthetic_turn_episode.py check "${args[@]}" "$out/$run/readback.json"
  done
  "$R1_PY" pipeline/agent6/test/checks/compare_turn_replays.py "$out/$mode/episode.hdf5" "$out/${mode}_replay/episode.hdf5" "$out/$mode/comparison.json"
done
