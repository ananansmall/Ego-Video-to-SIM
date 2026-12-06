#!/usr/bin/env bash
set -euo pipefail
: "${R1_PY:?set R1 Python}"
run=${1:?run directory}
f=inputs/frozen/chairbottle
parent=outputs/experiments/chairbottle-episode-20261202/chairbottle/evidence/multicontact_trace.npz
"$R1_PY" pipeline/agent5/prepare_derived_episode.py --output "$run/episode" --physics-dir "$run/physics" --frozen-parent --parent-package "$f/package" --parent-trace "$parent" --stage0-trace "$f/stage0_trace.npz" --source-video "$f/chairbottle.mp4" --registered-cameras "$f/registered_cameras_37frames.npz"
"$R1_PY" pipeline/agent3/stage2/export_mobile_episode.py "$run/episode" "$run/episode/frozen" "$f/chairbottle.mp4"
"$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$run/episode/episode.hdf5" --evidence "$run/episode/evidence" > "$run/readback.json"
