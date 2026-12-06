#!/usr/bin/env bash
# Run from a clean repository root. Each mode consumes exactly the same package and source.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
source pipeline/portable_env.sh
: "${R1_PY:?Set R1_PY to Python with the installed R1/SAPIEN runtime}"
: "${1:?Pass an empty result directory}"
mkdir -p "$1"
out=$(realpath "$1")
f=inputs/frozen/chairbottle
for mode in route camera stations; do
    args=()
    case "$mode" in
        camera) args+=(--follow-camera);;
        stations) args+=(--follow-camera --plan-camera-stance);;
    esac
    [[ ! -e "$out/$mode" ]] || { echo "Output already exists: $out/$mode" >&2; exit 1; }
    "$R1_PY" pipeline/agent3/stage0/stage0_render.py --stage 0 --ik-preflight --whole-body \
       --trace "$f/stage0_trace.npz" --package "$f/package" --video "$f/chairbottle.mp4" \
       --source-cameras "$f/registered_cameras_37frames.npz" --max-frames "${2:-592}" \
       --out "$out/$mode" "${args[@]}"
done
