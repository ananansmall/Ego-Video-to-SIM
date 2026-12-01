#!/usr/bin/env bash
set -euo pipefail

work="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$work/../../.." && pwd)"
out="${1:?Usage: run_full_scene.sh /absolute/output /absolute/ras-dir|ik-diagnostic}"
ras="${2:?Provide the original RAS output directory, or explicitly request ik-diagnostic}"
[[ "$out" == /* && ( "$ras" == /* || "$ras" == ik-diagnostic ) ]]
frozen="${FULL_SCENE_FROZEN_RUN:-$work/finish-full.qHL9Je}"
python="${CONDA_ENVS:-$HOME/miniconda3/envs}/embodiedgen/bin/python"
video="$repo/examples/456483158.mp4"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$out"
if [[ "$ras" == ik-diagnostic ]]; then
    test ! -e "$out/refined"
    cp -r "$frozen/refined" "$out/refined"
    "$python" - "$out/refined/geometry.json" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
data = json.loads(path.read_text())
data['ik_only_diagnostic'] = True
path.write_text(json.dumps(data, indent=2)+'\n')
PY
else
    "$python" "$work/prepare_full_scene.py" "$ras" "$video" "$work/ras_raw.npz" "$frozen" "$out"
fi
cmp "$frozen/refined/paired_targets.npz" "$out/refined/paired_targets.npz"
"$python" "$work/repair_scene_ik.py" "$out/refined" "$frozen/refined_ik/ik_plan.npz" "$out/refined_ik/ik_plan.npz" \
    | tee "$out/ik.log"
if [[ "$ras" != ik-diagnostic ]]; then
    # Measure the held transform on these collision triangles, then add it to IK.
    "$python" "$work/replay_paired_scene.py" "$out/refined" "$out/held_calibration" \
        --plan "$out/refined_ik/ik_plan.npz" | tee "$out/held_calibration.log"
    "$python" "$work/repair_scene_ik.py" "$out/refined" "$frozen/refined_ik/ik_plan.npz" "$out/refined_ik/ik_plan.npz" \
        --held-trace "$out/held_calibration/exec_trace.npz" | tee "$out/carry_ik.log"
fi
bash "$work/run_pipeline.sh" "$out" physics | tee "$out/physics.log"
bash "$work/run_pipeline.sh" "$out" render | tee "$out/render.log"
"$python" "$work/review_full_scene.py" "$out" "$frozen"
bash "$work/run_pipeline.sh" "$out" check | tee "$out/check.log"
