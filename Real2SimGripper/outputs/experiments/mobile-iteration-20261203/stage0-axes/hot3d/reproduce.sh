#!/usr/bin/env bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${1:?Pass a fresh output directory}"
mkdir -p "$1"
out=$(realpath "$1")
cd "$repo"
source pipeline/portable_env.sh
: "${R1_PY:?Set R1_PY to the Python with NumPy, SciPy, SAPIEN, OpenCV, and imageio-ffmpeg}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
f="$repo/inputs/frozen/hot3d"
d="$repo/outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203"
trace="$d/parent-svd/dual_stage0_trace.npz"
prior="$d/parent-svd/stage0_0_frame_errors.csv"
landmarks="$d/official_landmarks.npz"
source_video="$f/hot3d_002078_214camera.mp4"
preview="$out/package"
if [ -e "$preview" ]; then
    echo "Choose a fresh output directory. Package already exists at $preview" >&2
    exit 1
fi
cp -R "$f/package" "$preview"
cp "$work/svd_preview_manifest.json" "$preview/agile_pair_manifest.json"
upright="$d/official_two_hands_upright.mp4"
cameras="$d/upright_cameras.npz"
code="$repo/pipeline/agent3/test/checks/stage0_axes_hot3d"
test -s "$upright" && test -s "$cameras"
"$R1_PY" "$code/run_stage0.py" "$repo" "$out/baseline" --stage 0 --ik-preflight --whole-body \
    --trace "$trace" --package "$preview" --video "$source_video"
cmp "$prior" "$out/baseline/stage0_0_frame_errors.csv"
"$R1_PY" "$code/analyze.py" "$repo" "$preview" "$trace" "$landmarks" \
    "$out/baseline" "$prior" "$out/evidence"
"$R1_PY" "$code/render_axes.py" "$repo" "$preview" "$out/evidence/axis_poses.npz" \
    "$out/evidence/axis_frames.csv" "$upright" "$cameras" "$out/evidence/four_view.mp4"
if [ "${2:-}" = --seed-ab ]; then
    "$R1_PY" "$code/run_stage0.py" "$repo" "$out/seed-only" --stage 0 --ik-preflight --whole-body \
        --left-seed-poses "$out/evidence/axis_poses.npz" --trace "$trace" --package "$preview" --video "$source_video"
    "$R1_PY" "$code/compare_seed.py" "$out/baseline" "$out/seed-only" "$out/evidence/seed_only_ab.json"
    cp "$out/seed-only/stage0_0_frame_errors.csv" "$out/evidence/seed_only_frames.csv"
    cp "$out/seed-only/commands.npz" "$out/evidence/seed_only_commands.npz"
fi
