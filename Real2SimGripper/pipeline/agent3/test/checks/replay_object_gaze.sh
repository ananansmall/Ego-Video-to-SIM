#!/usr/bin/env bash
set -euo pipefail
: "${R1_PY:?set R1 Python}" "${PINK_PYTHON:?set Pink Python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pkg=${1:?pass a suite package or its derived package}
run=${2:?pass a new output directory}
parent_trace=${3:?pass the parent evidence/multicontact_trace.npz}
if [[ -f "$pkg/augmentation.json" ]]; then
  sample=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["case"])' "$pkg/augmentation.json")
  package_args=(--variant-package "$pkg")
else
  sample=$(python3 - "$pkg" <<'CASE'
import json, sys
from pathlib import Path
cases = json.loads(Path("configs/mobile/mobile_suite.json").read_text())["cases"]
matches = [name for name, case in cases.items() if Path(case["package"]).resolve() == Path(sys.argv[1]).resolve()]
if len(matches) != 1:
    raise SystemExit("Expected exactly one frozen suite package or a derived augmentation receipt")
print(matches[0])
CASE
  )
  package_args=(--frozen-parent)
fi
phase=${4:-carry}
config=${5:-configs/mobile/mobile_physics_gates.json}
case "$phase" in
  off) experiment=() ;;
  fixed-base) experiment=(--fixed-base) ;;
  whole|carry|carry-frustum) experiment=(--ik-object-gaze "$phase") ;;
  *) echo "Unknown station/view comparison: $phase" >&2; exit 2 ;;
esac
case ${6:-baseline} in
  baseline) ;;
  release-station) experiment+=(--release-station-view) ;;
  xy-offset)
    [[ $# -eq 8 ]] || { echo "xy-offset requires DX DY in metres" >&2; exit 2; }
    experiment+=(--release-station-xy-offset-m "${7:?}" "${8:?}") ;;
  *) echo "Unknown station mode: $6" >&2; exit 2 ;;
esac
test ! -e "$run/physics"
mkdir -p "$run"
mapfile -t runner < <(python3 -c 'import json;print(*json.load(open("configs/mobile/mobile_suite.json"))["runner_args"],sep="\n")')
mapfile -t media < <(python3 -c 'import json;import sys; c=json.load(open("configs/mobile/mobile_suite.json"))["cases"][sys.argv[1]]; print(c["video"]); print(c["stage0"]); print(c["package"])' "$sample")
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$pkg" "$run/physics" "${runner[@]}" --config "$config" --carry-slip-feedback --continuous-seat-ik "${experiment[@]}" > "$run/physics.log" 2>&1
"$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$pkg" "$run/physics" > "$run/audit.log"
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$pkg" "$run/physics" --source "${media[0]}" --stage0 "${media[1]}" > "$run/render.log" 2>&1
"$R1_PY" pipeline/agent3/test/checks/audit_head_visibility.py "$pkg" "$run/physics" "$run/head_visibility.csv" > "$run/visibility.log" 2>&1
"$R1_PY" pipeline/agent5/prepare_derived_episode.py --output "$run/episode" --physics-dir "$run/physics" "${package_args[@]}" --parent-package "${media[2]}" --parent-trace "$parent_trace" --stage0-trace "${media[1]}" --source-video "${media[0]}"
"$R1_PY" pipeline/agent3/stage2/export_mobile_episode.py "$run/episode" "$run/episode/frozen" "${media[0]}"
"$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$run/episode/episode.hdf5" --evidence "$run/episode/evidence" > "$run/readback.json"
"$R1_PY" pipeline/agent6/test/checks/check_episode_mounts.py "$run/episode/episode.hdf5" > "$run/mounts.json"
"$R1_PY" pipeline/agent6/test/checks/check_task_view.py "$run/episode/episode.hdf5" "$run/head_visibility.csv" "$run/coverage.json"
