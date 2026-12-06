#!/usr/bin/env bash
set -euo pipefail
b=outputs/experiments/agent3-station-20261203/chairbottle/coord-physics
mode=${1:?A-current or B-current}
out=${2:-$b/$mode}
case "$mode" in A-current) flag=();; B-current) flag=(--coordinate-release-arms);; *) exit 2;; esac
test ! -e "$out/physics/multicontact_trace.npz"
mkdir -p "$out"
source pipeline/portable_env.sh
: "${PINK_PYTHON:?set PINK_PYTHON to the Pink interpreter}"
"$PINK_PYTHON" -I -c "import pink"
check=pipeline/agent3/test/checks/check_replay_runtime.py
if ! "$R1_PY" "$check" pipeline/dependencies/requirements-r1-physics.txt > "$out/physics_runtime.json"; then
    echo "Physics runtime differs from the published pins; see physics_runtime.json" >&2
fi
if ! "$PINK_PYTHON" "$check" pipeline/dependencies/requirements-pink-worker.txt > "$out/pink_runtime.json"; then
    echo "Pink runtime differs from the published pins; see pink_runtime.json" >&2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=pipeline/agent3/stage2; f=inputs/frozen/chairbottle
"$R1_PY" "$p/replay_multicontact.py" "$f/package" "$out/physics" --contact-policy --speed .5 --no-second-pass --carry-path source --settled-release --measured-lock-rejoin --pink-acquire-ik --acquire-clearance --no-head-ik --config "$b/policy.json" "${flag[@]}" > "$out/physics.log" 2>&1
"$R1_PY" "$p/audit_contact_replay.py" "$f/package" "$out/physics" > "$out/audit.log"
"$R1_PY" "$p/render_multicontact.py" "$f/package" "$out/physics" --source "$f/chairbottle.mp4" --stage0 "$f/stage0_trace.npz" --registered-cameras "$f/registered_cameras_37frames.npz" > "$out/render.log" 2>&1
"$R1_PY" pipeline/agent3/test/checks/audit_head_visibility.py "$f/package" "$out/physics" "$out/head_visibility.csv" > "$out/visibility.log"
