#!/usr/bin/env bash
set -euo pipefail
b=outputs/experiments/observed-hand-object-20261204
p="$b/bimanual-dense-package-v2"
a="$b/local-carry-height-20261205/B"
out="${1:?fresh output directory}"
mkdir "$out"
"${PIN_PY:?set Python with Pinocchio and trimesh}" -m pipeline.agent3.test.checks.plan_release_station \
  "$p" "$a/physics" configs/mobile/mobile_physics_gates.json \
  --fixed-station "$b/release-occlusion-margin-20261204/station-plan.json" >"$out/fitted-station.json"
receipt="$b/release-posture-20261205/fitted-station.json"
"${R1_PY:?}" - "$receipt" "$out/fitted-station.json" <<'CHECK'
import json
import sys

frozen, rebuilt = [json.load(open(path)) for path in sys.argv[1:]]
for key in ("pair_sha256", "baseline_trace_sha256", "selected", "carry_torso_reference_rad"):
    if frozen[key] != rebuilt[key]:
        raise SystemExit(f"Station screen changed: {key}")
CHECK
mkdir "$out/B"
bash "$b/release-rejoin-gaze-20261204/reproduce.sh" "$out/B" \
  --release-station-plan "$receipt" --reserve-passive-release-joints \
  --replay-release-source-tail --preserve-source-carry-geometry --local-source-carry-height
"${R1_PY:?}" pipeline/agent3/test/checks/compare_carry_layers.py "$p/paired_targets.npz" \
  "$out/B/physics/multicontact_trace.npz" "$out/B/carry-progress.csv" \
  --geometry "$p/geometry.json" --physics-gates configs/mobile/mobile_physics_gates.json
"$R1_PY" pipeline/agent5/prepare_derived_episode.py --frozen-parent --parent-package "$p" \
  --parent-trace "$b/neighbor-ik-ab/physics-b/evidence/multicontact_trace.npz" \
  --stage0-trace "$p/stage0_trace.npz" --source-video "$p/source_2x.mp4" \
  --physics-dir "$out/B/physics" --output "$out/B/episode"
"$R1_PY" pipeline/agent3/stage2/export_mobile_episode.py "$out/B/episode" "$out/B/episode/frozen" "$p/source_2x.mp4"
"$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$out/B/episode/episode.hdf5" > "$out/B/readback.json"
"$R1_PY" pipeline/agent6/test/checks/check_episode_mounts.py "$out/B/episode/episode.hdf5" > "$out/B/mounts.json"
