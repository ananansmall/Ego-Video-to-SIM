#!/usr/bin/env bash
set -euo pipefail
ROOT=/cto_studio/linzhengan/3d_ws/Real2SimGripper
RUN="$ROOT/examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf"
PY=/tmp/embodiedgen-local/bin/python
CODEC=/home/linzhengan/miniconda3/envs/sam3/bin
export PATH="$CODEC:$PATH" IMAGEIO_FFMPEG_EXE="$CODEC/ffmpeg"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=5
cd "$RUN"
mkdir -p legacy hermite
"$PY" runtime_replay.py "$RUN/package" "$RUN/legacy" --plan "$RUN/plan/ik_plan.npz" --arm-control legacy 2>&1 | tee legacy/physics.log
"$PY" runtime_replay.py "$RUN/package" "$RUN/hermite" --plan "$RUN/plan/ik_plan.npz" --arm-control hermite --control-window 499 520 2>&1 | tee hermite/physics.log

