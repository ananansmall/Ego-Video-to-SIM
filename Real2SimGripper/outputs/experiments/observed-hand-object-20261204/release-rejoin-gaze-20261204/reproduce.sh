#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHON="${R1_PY:?}" PINK_PYTHON="${PINK_PYTHON:?}" PYTHONDONTWRITEBYTECODE=1
out="${1:?existing new run directory}"
shift
b=outputs/experiments/observed-hand-object-20261204
p="$b/bimanual-dense-package-v2"
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$p" "$out/physics" \
  --contact-policy --speed .5 --no-second-pass --carry-path source --follow-base-route \
  --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik \
  --rest-before-source-rejoin --record-issued-drives --config configs/mobile/mobile_physics_gates.json \
  --preflight-ik-seed "$b/neighbor-ik-ab/continuous_plan.npz" \
  --refit-passive-wrist --scene-geometry-correction --continuous-release-rejoin "$@"
"$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$p" "$out/physics"
"$R1_PY" pipeline/agent3/test/checks/audit_bimanual_physics.py \
  "$p/paired_targets.npz" "$out/physics/multicontact_trace.npz" "$out/bilateral-errors.json"
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$p" "$out/physics" \
  --source "$p/source_2x.mp4" --stage0 "$p/stage0_trace.npz"
"$R1_PY" pipeline/agent3/test/checks/audit_head_visibility.py "$p" "$out/physics" "$out/head-visibility.csv"
