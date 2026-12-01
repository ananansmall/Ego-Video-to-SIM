#!/usr/bin/env bash
# Stage 0 first-pass freeze for the round4 five-case review.
#
# From-zero driver for one sample: freeze the shared one-pass smoothing policy
# (round4/shared_stage0_config.json) onto the frozen input trace, write the
# per-frame diff and manifest, render the whole-trace R1 + object + source-video
# 3D replay, and record the first unreachable pad target.
#
#   usage: run_stage0_firstpass.sh 456|ep4
#
# script semantics:
#   * --stage 0 --package <template> --trace <frozen input> --video <source>
#     keeps the template package's geometry/supports but renders the FROZEN
#     trace (template packages carry no merge manifest, so the stage-0 trace
#     path does not run a pair-hash gate).
#   * --contact-windows for 456 = the registered four windows (round3 sample
#     asset); for ep4 = the explicit empty-window baseline.
#   * --world-registration = the sample's registration evidence.
#   * Outputs land in round4/<sample>/stage0-firstpass-v1/.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../../../.." && pwd)"   # Real2SimGripper
round="$repo/examples/r1_multicontact/runs/five-case-review"
py="${R1_PY:-/home/linzhengan/miniconda3/envs/embodiedgen/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"

sample="$1"
config="$round/round4/shared_stage0_config.json"
case "$sample" in
456)
  trace="$repo/examples/456483158-mobile-grasp/runs/stage0-consolidation-v1/stage0/stage0_trace.npz"
  video="$repo/examples/456483158.mp4"
  package="$repo/examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2"
  windows="$round/round3/456/agile_windows.json"
  registration="$round/round3/456/world_registration.json"
  ;;
ep4)
  trace="$round/round3/ep4/source_freeze/stage0/stage0_trace.npz"
  video="$repo/examples/file-003.mp4"
  package="$repo/examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package"
  windows="$round/round3/ep4/agile_windows.json"
  registration="$round/round3/ep4/world_registration.json"
  ;;
*)
  echo "unknown sample '$sample' (456|ep4)" >&2; exit 2 ;;
esac
out="$round/round4/$sample/stage0-firstpass-v1"
mkdir -p "$out"

"$py" "$repo/scripts/stage0_freeze.py" --trace "$trace" --config "$config" \
  --contact-windows "$windows" --package "$package" \
  --world-registration "$registration" --out "$out"

"$py" "$repo/scripts/stage0_render.py" --stage 0 --package "$package" \
  --trace "$out/stage0_trace.npz" --video "$video" --out "$out/stage0_render"

"$py" "$repo/scripts/stage0_reachability_record.py" --trace "$out/stage0_trace.npz" \
  --out "$out/reachability" --label "$sample"

echo "round4 Stage 0 first-pass for $sample -> $out"
