#!/usr/bin/env bash
set -euo pipefail
ROOT=/cto_studio/linzhengan/3d_ws/Real2SimGripper
RUN="${ROOT}/examples/egoexplore/ep5/hoi-release-openramp.b6T2n8"
PY=/tmp/embodiedgen-local/bin/python
CODEC=/home/linzhengan/miniconda3/envs/sam3/bin
export PATH="${CODEC}:${PATH}" IMAGEIO_FFMPEG_EXE="${CODEC}/ffmpeg"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=5
cd "${RUN}"
mkdir -p A_ramp_legacy B_ramp_fixed
"${PY}" runtime_replay_A.py "${RUN}/package" "${RUN}/A_ramp_legacy" --plan "${RUN}/plan/ik_plan.npz" --arm-control hermite --control-window 499 520 2>&1 | tee A_ramp_legacy/physics.log
"${PY}" runtime_replay_B.py "${RUN}/package" "${RUN}/B_ramp_fixed" --plan "${RUN}/plan/ik_plan.npz" --arm-control hermite --control-window 499 520 2>&1 | tee B_ramp_fixed/physics.log
