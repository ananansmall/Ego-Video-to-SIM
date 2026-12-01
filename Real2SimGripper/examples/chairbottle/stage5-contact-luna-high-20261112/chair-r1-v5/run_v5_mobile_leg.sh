#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage:"
  echo "  run_v5_mobile_leg.sh prepare MANIFEST OUT"
  echo "  run_v5_mobile_leg.sh execute OUT APPROVAL_JSON"
}

mode="${1:-}"
case "$mode" in
  prepare)
    manifest="${2:?}"; out="${3:?}"
    [[ "$out" == /* ]]
    ;;
  execute)
    out="${2:?}"; approval="${3:?}"
    [[ "$out" == /* && "$approval" == /* ]]
    ;;
  *) usage >&2; exit 2 ;;
esac

work="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$work" rev-parse --show-toplevel)"
python="${CONDA_ENVS:-/home/linzhengan/miniconda3/envs}/embodiedgen/bin/python"
mode_runner="$work/replay_v5_mode.py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

if [[ "$mode" == prepare ]]; then
  "$python" "$work/build_mobile_leg_package.py" "$manifest" "$out"
  "$python" "$mode_runner" plan "$out/package" "$out/ik"
  exit
fi

package="$out/package"
plan="$out/ik/ik_plan.npz"
metrics="$out/ik/ik_metrics.json"
[[ -s "$package/paired_targets.npz" && -s "$package/geometry.json" ]]
[[ -s "$plan" && -s "$metrics" && -s "$approval" ]]
[[ ! -e "$out/replay/exec_trace.npz" ]]
"$python" "$work/verify_mobile_plan_approval.py" "$package" "$plan" "$metrics" "$approval"
"$python" "$mode_runner" physics "$package" "$out/replay" --plan "$plan"
"$python" "$mode_runner" render "$package" "$out/replay" --trace "$out/replay/exec_trace.npz"

source_video="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_video_path"])' "$package/geometry.json")"
read -r source_first source_last < <("$python" -c 'import numpy as np,sys; f=np.load(sys.argv[1])["src_frames"]; print(int(f[0]),int(f[-1]))' "$package/paired_targets.npz")
"$python" "$repo/scripts/render_source_and_sim.py" \
  --source "$source_video" --sim "$out/replay/four_views.mp4" \
  --out "$out/replay/source_and_sim.mp4" \
  --source-start-frame "$source_first" --source-stop-frame "$((source_last+1))" \
  --panels "Front | PhysX" "Side | PhysX" "R1 right wrist | PhysX" "Overhead | PhysX"
echo "Rendered source_and_sim.mp4 and independent robot_fpv.mp4 under $out/replay"
