#!/usr/bin/env bash
set -euo pipefail
root=outputs/experiments/observed-hand-object-20261204
out="${1:?new output directory}"
p="$root/bimanual-dense-package-v2"
parent="$root/neighbor-ik-ab/physics-b/evidence/multicontact_trace.npz"
station="$root/release-occlusion-margin-20261204/station-plan.json"
mkdir "$out"
for case in A B; do
  mkdir "$out/$case"
  flags=(--replay-release-source-tail --preserve-source-carry-geometry)
  if [[ "$case" == B ]]; then
    flags+=(--local-source-carry-height)
  fi
  bash "$root/release-rejoin-gaze-20261204/reproduce.sh" "$out/$case" \
    --release-station-plan "$station" --reserve-passive-release-joints "${flags[@]}"
  "${R1_PY:?}" pipeline/agent3/test/checks/compare_carry_layers.py "$p/paired_targets.npz" \
    "$out/$case/physics/multicontact_trace.npz" "$out/$case/carry-progress.csv" \
    --geometry "$p/geometry.json" --physics-gates configs/mobile/mobile_physics_gates.json
  "${R1_PY:?}" pipeline/agent5/prepare_derived_episode.py --frozen-parent --parent-package "$p" \
    --parent-trace "$parent" --stage0-trace "$p/stage0_trace.npz" --source-video "$p/source_2x.mp4" \
    --physics-dir "$out/$case/physics" --output "$out/$case/episode"
  "$R1_PY" pipeline/agent3/stage2/export_mobile_episode.py "$out/$case/episode" \
    "$out/$case/episode/frozen" "$p/source_2x.mp4"
  "$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$out/$case/episode/episode.hdf5" \
    > "$out/$case/readback.json"
  "$R1_PY" pipeline/agent6/test/checks/check_episode_mounts.py "$out/$case/episode/episode.hdf5" \
    > "$out/$case/mounts.json"
done
