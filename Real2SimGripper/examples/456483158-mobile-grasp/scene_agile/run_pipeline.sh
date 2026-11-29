#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash run_pipeline.sh /absolute/run-directory [stage] [baseline|refined]
Stages:
  preflight   Verify the source video and prepared inputs
  map         Run ReplicateAnyScene on the source frames
  scene       Fit gravity, scale and table/chair geometry from the map
  seed        Export the original AGILE pair in the calibrated scene
  agile       Refine the AGILE hand/object pair against the scene
  pair        Export the refined, frame-matched world targets and mesh
  contact     Refine contact windows and seat the initial object on the table
  contact-full  Build the contact pair and run full IK, physics, render and check
  finish      Keep a verified prefix, continue with a smooth base and gated placement, and export 300 frames
  ik          Solve and save the R1 whole-body plan
  physics     Execute the saved plan with PhysX and write a verdict
  render      Render the saved execution trace and compose the source view
  check       Read the verdict and exit 1 for a rejected training sample
  all         Run the stages and render baseline and refined results (default)
Stages consume existing artifacts and do not rerun their prerequisites.
Set RAS_ROOT for map/all. Set AGILE_ALIGNED on pair to reuse a completed export.
Set CONTACT_INPUT to choose an existing aligned pair for contact/contact-full.
Set FINISH_INPUT to the frozen verified run and VIDEO_SCENE_ASSET to a same-video scene asset directory for finish.
HELP
}
if [[ $# == 0 || "$1" == --help || "$1" == -h ]]; then
    usage
    exit 0
fi

work="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$work/../../.." && pwd)"
out="$1"
stage="${2:-all}"
variant="${3:-refined}"
if [[ "$out" != /* || $# -gt 3 || "$variant" != baseline && "$variant" != refined ]]; then
    usage >&2
    exit 2
fi
agile="${AGILE_ROOT:-/cto_studio/linzhengan/mano_ws/AGILE}"
envs="${CONDA_ENVS:-$HOME/miniconda3/envs}"
dino="${DINO_MODEL_PATH:-/cto_studio/linzhengan/mano_ws/GENMO/weights/dinov3-vitl16}"
weights="${VGGT_CHECKPOINT:-/cto_studio/linzhengan/mano_ws/vggt-omega/checkpoints/VGGT-Omega-1B-512/vggt_omega_1b_512.pt}"
phases="/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/pickplace_456483158/state_labels.json"
seed="$agile/output/456483158"
seed_aligned="$seed/runs/opt_ef3r/aligned"
video="$repo/examples/456483158.mp4"
original="$(dirname "$repo")/456483158.mp4"
python="$envs/embodiedgen/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

require_files() {
    local path
    for path in "$@"; do
        [[ -s "$path" ]] || { printf 'Missing input for %s: %s\n' "$stage" "$path" >&2; exit 2; }
    done
}

preflight() {
    require_files "$original" "$video" "$phases" "$seed_aligned/export_metadata.json" \
        "$seed_aligned/camera_data.npz" "$seed_aligned/object_poses.npz" "$seed_aligned/object_mesh.obj" \
        "$seed_aligned/optimized_mano_joints.npz" "$seed_aligned/material_0.png" \
        "$seed/seq_ef3r/mask/hand/00000.png" "$seed/seq_ef3r/mask/object/00000.png"
    cmp -s "$original" "$video" || { echo 'The project video differs from the original.' >&2; exit 2; }
    sha256sum "$video"
}

map_stage() {
    local ras="${RAS_ROOT:?Set RAS_ROOT to the ReplicateAnyScene checkout}"
    require_files "$ras/src/vggt_omega_predict.py" "$weights" "$video"
    if [[ -L "$out/ras_raw.npz" || -L "$out/ras_raw.ply" ]]; then
        echo 'This directory links to an existing map. Use a new run directory for map.' >&2
        exit 2
    fi
    PYTHONPATH="$ras" "$envs/vggt-omega/bin/python" "$work/run_ras_map.py" \
        --video "$video" --checkpoint "$weights" --output "$out"
}

scene_stage() {
    require_files "$out/ras_raw.npz"
    "$python" "$work/build_paired_scene.py" --map "$out/ras_raw.npz" \
        --mask-dir "$seed/seq_ef3r/mask" --output "$out/scene" --scene-only
}

bridge() {
    require_files "$out/ras_raw.npz" "$out/scene/calibration.json" "$1/export_metadata.json" "$phases"
    "$python" "$work/build_paired_scene.py" \
        --map "$out/ras_raw.npz" --scene-dir "$out/scene" --aligned "$1" \
        --mask-dir "$seed/seq_ef3r/mask" --phase-labels "$phases" --output "$2"
}

agile_stage() (
    require_files "$out/ras_raw.npz" "$out/scene/calibration.json" "$out/baseline/geometry.json" "$out/baseline/case_metric.obj" \
        "$seed/runs/opt_ef3r/config.json" "$dino/config.json" "$phases"
    if [[ -e "$out/agile_ras/aligned/export_metadata.json" ]]; then
        echo 'AGILE already has a completed export here. Use pair or use a new run directory.' >&2
        exit 2
    fi
    python3 - "$out" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
scene = json.loads((run / 'scene/calibration.json').read_text())
seed = json.loads((run / 'baseline/geometry.json').read_text())
digest = hashlib.sha256()
with (run / 'ras_raw.npz').open('rb') as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
if digest.hexdigest() != scene['map_sha256'] or any(seed.get(k) != v for k, v in scene.items()):
    raise SystemExit('AGILE seed does not match the current map and scene. Run scene and seed again.')
PY
    cd "$agile"
    PYTHONPATH="$agile" DINO_MODEL_PATH="$dino" HF_HUB_OFFLINE=1 AGILE_RENDER_MAX_PIX=190000 \
        "$envs/agile-optim/bin/python" "$work/refine_agile_in_scene.py" \
        --map "$out/ras_raw.npz" --geometry "$out/baseline/geometry.json" \
        --seed-aligned "$seed_aligned" --config "$seed/runs/opt_ef3r/config.json" \
        --phases "$phases" --output "$out/agile_ras"
)

ik_stage() {
    require_files "$out/$1/paired_targets.npz" "$out/$1/geometry.json"
    "$python" "$work/replay_paired_scene.py" "$out/$1" "$out/${1}_ik" \
        --base-lead "${BASE_LEAD_S:-.35}" --plan-only
}

contact_stage() {
    local source="${CONTACT_INPUT:-$work/paired_refined}"
    require_files "$source/paired_targets.npz" "$source/geometry.json" "$source/pair_evidence.csv"
    "$python" "$work/refine_contact_windows.py" "$source" "$out/refined" \
        --grasp 42 70 --contact-anchor 124 --lift-start 78 --seat 210 220 225 --release 230 242
}

physics_stage() {
    require_files "$out/$1/paired_targets.npz" "$out/${1}_ik/ik_plan.npz"
    "$python" "$work/replay_paired_scene.py" "$out/$1" "$out/${1}_replay" \
        --plan "$out/${1}_ik/ik_plan.npz"
}

render_stage() {
    local package="$out/$1" replay="$out/${1}_replay" first stop
    require_files "$package/paired_targets.npz" "$replay/exec_trace.npz" "$video"
    "$python" "$work/replay_paired_scene.py" "$package" "$replay" --render-trace "$replay/exec_trace.npz"
    read -r first stop < <("$python" -c \
        'import sys, numpy as np; frames=np.load(sys.argv[1])["src_frames"]; print(frames[0], frames[-1]+1)' \
        "$package/paired_targets.npz")
    "$python" "$repo/scripts/render_source_and_sim.py" \
        --source "$video" --sim "$replay/four_views.mp4" --out "$replay/source_and_sim.mp4" \
        --source-start-frame "$first" --source-stop-frame "$stop" \
        --panels "Front | PhysX" "Side | PhysX" "R1 wrist camera | PhysX" "Overhead | PhysX"
}

check_stage() {
    local replay="$out/${1}_replay"
    require_files "$replay/verdict.json" "$replay/exec_trace.npz"
    PYTHONPATH="$work" "$python" - "$out/$1" "$replay" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from replay_paired_scene import package_sha256

package, replay = map(Path, sys.argv[1:])
verdict_path = replay / 'verdict.json'
verdict = json.loads(verdict_path.read_text())
trace_digest = hashlib.sha256((replay / 'exec_trace.npz').read_bytes()).hexdigest()
if verdict.get('package_sha256') != package_sha256(package) or verdict.get('trace_sha256') != trace_digest:
    print('Verdict belongs to a different package or trace. Run physics again.', file=sys.stderr)
    raise SystemExit(2)
print(json.dumps(verdict, indent=2))
if not verdict["training_data_pass"]:
    raise SystemExit(f'Physical validation rejected this sample; see {verdict_path}')
PY
}

case "$stage" in
    preflight) preflight ;;
    map) map_stage ;;
    scene) scene_stage ;;
    seed) bridge "$seed_aligned" "$out/baseline" ;;
    agile) agile_stage ;;
    pair) bridge "${AGILE_ALIGNED:-$out/agile_ras/aligned}" "$out/refined" ;;
    contact) contact_stage ;;
    contact-full)
        contact_stage
        ik_stage refined
        physics_stage refined
        render_stage refined
        check_stage refined
        ;;
    finish)
        frozen="${FINISH_INPUT:-$work/retarget-full.XmPsVi}"
        asset="${VIDEO_SCENE_ASSET:?Set VIDEO_SCENE_ASSET to the same-video scene export directory}"
        require_files "$asset/video_scene.glb" "$asset/video_scene.json" "$work/ras_raw.npz"
        "$python" "$work/finish_456.py" "$frozen" "$work/ras_raw.npz" "$asset" "$out"
        physics_stage refined
        render_stage refined
        check_stage refined
        ;;
    ik) ik_stage "$variant" ;;
    physics) physics_stage "$variant" ;;
    render) render_stage "$variant" ;;
    check) check_stage "$variant" ;;
    all)
        preflight
        map_stage
        scene_stage
        bridge "$seed_aligned" "$out/baseline"
        agile_stage
        bridge "$out/agile_ras/aligned" "$out/refined"
        for item in baseline refined; do
            ik_stage "$item"
            physics_stage "$item"
            render_stage "$item"
        done
        check_stage refined
        ;;
    *) usage >&2; exit 2 ;;
esac
