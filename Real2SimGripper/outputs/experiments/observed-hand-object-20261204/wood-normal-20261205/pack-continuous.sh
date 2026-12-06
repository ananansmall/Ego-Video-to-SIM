#!/usr/bin/env bash
set -euo pipefail
run=${1:?path to completed continuous replay}
b=outputs/experiments/observed-hand-object-20261204
p=inputs/frozen/chairbottle
"${R1_PY:?set SAPIEN Python}" pipeline/agent3/stage2/render_multicontact.py "$p/package" "$run/physics" \
  --source "$p/chairbottle.mp4" --stage0 "$p/stage0_trace.npz" --registered-cameras "$p/registered_cameras_37frames.npz"
"$R1_PY" pipeline/agent5/prepare_derived_episode.py --frozen-parent --parent-package "$p/package" \
  --parent-trace "$b/wood-station-20261205/continuous/episode/evidence/multicontact_trace.npz" \
  --stage0-trace "$p/stage0_trace.npz" --source-video "$p/chairbottle.mp4" \
  --physics-dir "$run/physics" --output "$run/episode" --registered-cameras "$p/registered_cameras_37frames.npz"
"$R1_PY" pipeline/agent3/stage2/export_mobile_episode.py "$run/episode" "$run/episode/frozen" "$p/chairbottle.mp4"
"$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$run/episode/episode.hdf5" >"$run/readback.json"
