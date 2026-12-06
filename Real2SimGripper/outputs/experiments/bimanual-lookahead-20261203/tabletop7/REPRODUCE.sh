#!/usr/bin/env bash
set -euo pipefail
# Run from repository root and pass a new empty output directory.
# Example: R1_PY=/path/to/python bash outputs/experiments/bimanual-lookahead-20261203/tabletop7/REPRODUCE.sh outputs/experiments/tabletop7-rerun
export R1_PY="${R1_PY:-python3}"
source pipeline/portable_env.sh
export PYTHON="$R1_PY"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
BATCH="${1:-outputs/experiments/bimanual-lookahead-20261203/tabletop7-rerun}"
if [[ -e "$BATCH" ]] && find "$BATCH" -mindepth 1 -print -quit | grep -q .; then
  echo "Output directory must be new or empty: $BATCH" >&2
  exit 2
fi
mkdir -p "$BATCH/fixed-base/plan" "$BATCH/fixed-base/baseline" "$BATCH/fixed-base/perturbed"
PLAN="$BATCH/fixed-base/plan/ik_plan.npz"
BASE="$BATCH/fixed-base/baseline"
PERT="$BATCH/fixed-base/perturbed"
# Fixed world station derived from the frozen original plan start; yaw is degrees.
timeout 180s "$R1_PY" examples/tabletop/7/replay_frozen.py inputs/tabletop/7/frozen/package "$BATCH/fixed-base/plan" --plan-only --base-station 0.1296129545609964 -0.23031221267149108 0.0
timeout 180s "$R1_PY" examples/tabletop/7/replay_frozen.py inputs/tabletop/7/frozen/package "$BASE" --plan "$PLAN"
# Seed-7 friction multiplier from the supported desktop7 A/B.
timeout 180s "$R1_PY" examples/tabletop/7/replay_frozen.py inputs/tabletop/7/frozen/package "$PERT" --plan "$PLAN" --object-friction-scale 0.8147665529666325
timeout 120s "$R1_PY" examples/tabletop/7/replay_frozen.py inputs/tabletop/7/frozen/package "$BASE" --render-trace "$BASE/exec_trace.npz"
"$R1_PY" pipeline/agent5/test/robotwin/check_r1_episode.py "$BASE/episode_diagnostic.hdf5" "$BASE" > "$BATCH/fixed-base/a5-readback.json"
"$R1_PY" test/tabletop/audit_pickplace_trace.py "$BASE" "$PERT" --support-s 1.0 --out "$BATCH/fixed-base/a6-trace-audit-support-1s.json"
"$R1_PY" -c "import json,sys; from pathlib import Path; p=Path(sys.argv[1]); root=Path(sys.argv[2]).resolve(); d=json.loads(p.read_text()); [r.update({\"run\":str(Path(r[\"run\"]).resolve().relative_to(root))}) for r in d[\"runs\"]]; p.write_text(json.dumps(d,indent=2)+chr(10))" "$BATCH/fixed-base/a6-trace-audit-support-1s.json" "$BATCH"
"$R1_PY" pipeline/agent6/test/checks/r1_camera_yaw.py > "$BATCH/a6-camera-yaw.json"
sha256sum "$PLAN" "$BASE/exec_trace.npz" "$PERT/exec_trace.npz" "$BASE/episode_diagnostic.hdf5" "$BASE/four_views.mp4" "$BASE/robot_fpv.mp4" > "$BATCH/hashes.sha256"
