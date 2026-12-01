#!/usr/bin/env bash
# Stage 0 first-pass freeze for the three ARCHIVED round4 samples
# (hot3d, hoi4d, chairbottle) — same contract as run_stage0_firstpass.sh
# for 456/ep4, but the three archived samples have NO frozen Stage 0 trace
# yet (round3 coverage.json trace:null), so this driver FIRST produces the
# stage0-source trace with the per-sample prepare_stage0.py, then runs the
# shared stage0_freeze.py with round4/shared_stage0_config.json.
#
# The contact-windows argument is omitted for all three archived samples:
# none of them has an agile_windows.json yet (HOT3D only has reference window
# frames in geometry provenance; HOI4D and chairbottle have only source timing
# evidence).  With --contact-windows absent, stage0_freeze derives protection
# from pad-object distance alone (shared policy, config protection section),
# which is the shared no-registered-window safety net.
#   usage: run_stage0_archived.sh hot3d|hoi4d|chairbottle
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../../../.." && pwd)"   # Real2SimGripper
round="$repo/examples/r1_multicontact/runs/five-case-review"
py="${R1_PY:-/home/linzhengan/miniconda3/envs/embodiedgen/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"

sample="$1"
config="$round/round4/shared_stage0_config.json"
src="$round/round4/$sample/prepare"
case "$sample" in
hot3d)
  pkg="$repo/examples/r1_multicontact/runs/five-case-review/round2/regression-hot3d/pair-002078-v6"
  ;;
hoi4d)
  pkg="$repo/examples/r1_multicontact/runs/five-case-review/round2/regression-hoi4d/package-extended-long"
  ;;
chairbottle)
  pkg="$repo/examples/r1_multicontact/runs/contact-policy-20261117/chairbottle/route-b-592/package"
  ;;
*)
  echo "unknown archived sample '$sample' (hot3d|hoi4d|chairbottle)" >&2; exit 2 ;;
esac
stage0_src="$round/round4/$sample/stage0-source"
out="$round/round4/$sample/stage0-firstpass-v1"
mkdir -p "$out"

"$py" "$src/prepare_stage0.py" --pkg "$pkg" --out "$stage0_src"

"$py" "$repo/scripts/stage0_freeze.py" --trace "$stage0_src/stage0_trace.npz" \
  --config "$config" --package "$pkg" --out "$out"   # no --contact-windows (none registered)

"$py" "$repo/scripts/stage0_render.py" --stage 0 --package "$pkg" \
  --trace "$out/stage0_trace.npz" --video "$(python3 -c "import json,sys;print(json.load(open('$src/inputs.json'))['video'])")" \
  --out "$out/stage0_render"

"$py" "$repo/scripts/stage0_reachability_record.py" --trace "$out/stage0_trace.npz" \
  --out "$out/reachability" --label "$sample"

echo "round4 Stage 0 first-pass (archived) for $sample -> $out"
