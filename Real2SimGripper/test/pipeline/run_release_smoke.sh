#!/usr/bin/env bash
# Verify the published inputs, recorded physics and episode. Requires only CPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
py=${R1_PY:-python3}
mkdir -p outputs/regression
run=$(mktemp -d "$PWD/outputs/regression/release-check.XXXXXXXX")
printf 'Run output: %s\n' "$run"
git rev-parse HEAD > "$run/revision.txt"
run_check() {
    local log=$1
    shift
    printf 'Running %s\n' "$log"
    if "$@" >"$run/$log" 2>&1; then
        printf 'PASS %s\n' "$log"
    else
        local status=$?
        cat "$run/$log" >&2
        return "$status"
    fi
}
run_check agent1-2-inputs.log "$py" test/pipeline/test_input_receipts.py
run_check agent2-handoff.log "$py" pipeline/agent2/test/checks/test_handoff_checks.py
run_check agent3-handoff.log "$py" -m unittest discover -s test/pipeline -p test_validate_mobile_suite_handoff.py
run_check agent3-five-replays.log "$py" -m unittest discover -s test/pipeline -p test_published_mobile_replays.py
run_check agent4-layout.json "$py" test/pipeline/chairbottle_support_variant.py \
    --source-package inputs/frozen/chairbottle/package --output-package "$run/variant" --dx-mm 50
run_check agent5-episode.json "$py" pipeline/agent5/test/robotwin/check_mobile_episode.py \
    outputs/experiments/chairbottle-episode-20261202/chairbottle/episode.hdf5
recorded="$PWD/outputs/experiments/scale-bimanual-20261203/hot3d-002078/historical-bimanual-episode"
sample="$run/hot3d-002078"
frozen="$run/hot3d-frozen"
mkdir -p "$sample" "$frozen"
ln -s "$recorded/evidence" "$sample/evidence"
ln -s "$recorded/evidence" "$frozen/package"
ln -s "$recorded/evidence/stage0_trace.npz" "$frozen/stage0_trace.npz"
for video in source_and_sim robot_head robot_wrist; do
    ln -s "$recorded/$video.mp4" "$sample/$video.mp4"
done
run_check agent5-bimanual-export.log "$py" pipeline/agent3/stage2/export_mobile_episode.py \
    "$sample" "$frozen" inputs/frozen/hot3d/hot3d_002078_214camera.mp4
run_check agent5-bimanual-readback.json "$py" pipeline/agent5/test/robotwin/check_mobile_episode.py "$sample/episode.hdf5"
run_check agent5-issued-left-fingers.json "$py" pipeline/agent5/test/robotwin/check_mobile_episode.py \
    outputs/experiments/scale-bimanual-20261203/agents3456/hot3d-left-replay/episode/episode.hdf5
run_check agent6-camera.log "$py" pipeline/agent6/test/checks/r1_camera_yaw.py
printf 'Release checks passed. Evidence: %s\n' "$run"
