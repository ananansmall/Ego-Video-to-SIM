#!/usr/bin/env bash
# Recreate the archived producer in an isolated directory and run one physical replay.
set -euo pipefail
mode=${1:?usage: reproduce.sh A-or-B fresh-output-directory}
out=${2:?supply a fresh output path}
case "$mode" in A|B) ;; *) echo "expected A or B" >&2; exit 2 ;; esac
carry=${3:-source}
case "$carry" in source|reference) ;; *) echo "expected source or reference carry path" >&2; exit 2 ;; esac
if [[ -e "$out" ]]; then echo "output path already exists" >&2; exit 2; fi
mkdir -p "$out"
out=$(cd "$out" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
producer="$out/producer"
mkdir "$producer"
git -C "$root" archive 603cdf0 pipeline scripts/compat configs/mobile | tar -x -C "$producer"
(cd "$producer" && patch --quiet -p1 < "$here/restore_producer.patch")
source "$root/pipeline/portable_env.sh"
export PINK_PYTHON=${PINK_PYTHON:?set PINK_PYTHON to the Pink interpreter}
p=${R1_PY:?set R1_PY to the SAPIEN interpreter}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
f="$root/inputs/frozen/chairbottle"
stage="$producer/pipeline/agent3/stage2"
camera=(--no-head-ik)
if [[ "$mode" == B ]]; then camera=(--head-camera-track "$f/registered_cameras_37frames.npz"); fi
phys="$out/physics"
"$p" "$stage/replay_multicontact.py" "$f/package" "$phys" --contact-policy --speed .5 --no-second-pass \
    --carry-path "$carry" --settled-release --measured-lock-rejoin --pink-acquire-ik --acquire-clearance \
    "${camera[@]}" --config "$producer/configs/mobile/mobile_physics_gates.json"
"$p" "$stage/render_multicontact.py" "$f/package" "$phys" --source "$f/chairbottle.mp4" \
    --stage0 "$f/stage0_trace.npz" --registered-cameras "$f/registered_cameras_37frames.npz"
"$p" "$stage/audit_contact_replay.py" "$f/package" "$phys"
"$p" "$root/pipeline/agent3/test/checks/audit_head_visibility.py" "$f/package" "$phys" "$out/head_visibility.csv"
"$p" "$root/pipeline/agent3/test/checks/compare_carry_layers.py" "$f/package/paired_targets.npz" "$phys/multicontact_trace.npz" "$out/layers.csv"
