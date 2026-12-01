#!/usr/bin/env bash
# Run the data-independent stages on one original video. The final stage needs
# the observed contact windows and the calibrated retarget pair for that run.
#
# Every generation step now runs through the unified entry point
# run_pipeline.py, which adds identity-keyed resume caching (cache keys are
# source-video hash, sample-config hash and asset hashes; no timestamps).
# This script keeps the original interface: two arguments, the same
# RAS_*/EF3R_*/R1_PY/R1_RUNNER environment variables, the same per-stage
# outputs, and the same "waiting for external inputs" exit-3 semantics.
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo 'Usage: run_video_to_r1.sh /path/to/source.mp4 /path/to/run' >&2
    exit 2
fi
video=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
: "${R1_PY:?Set R1_PY to the R1 interpreter}"
exec "$R1_PY" "$here/run_pipeline.py" --video "$video" --out "$out"
