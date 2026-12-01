#!/usr/bin/env bash
set -uo pipefail
BASE=/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116
RAS=/tmp/ras-file015.UBAoo8
VIDEO=/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4
MAP=/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/ras_raw.npz
VLM=/cto_studio/linzhengan/3d_ws/models/Qwen3.8-27B
STAGE1=$BASE/ras_gpu03_clip_relations/scene_file-004_stage1.json
KEYFRAMES=$BASE/ras_gpu03_clip_relations/keyframes
OUT=$BASE/ras_gpu03_full
PATH=$BASE/bin:/tmp/sam3d-local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin
PYTHONPATH=$RAS:/tmp/pkg-sam3:/tmp/pkg-sam3d-obj:/tmp/ras-extra
export PATH PYTHONPATH CUDA_VISIBLE_DEVICES=3
export RAS_FROZEN_MAP=$MAP RAS_VLM_DIR=$VLM
export RAS_STAGE1_JSON=$STAGE1 RAS_RESUME_OUTPUT_PATH=$OUT RAS_RESUME_KEYFRAMES=$KEYFRAMES
export CONDA_PREFIX=/tmp/sam3d-local CUDA_HOME=/tmp/sam3d-local
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test -s "$VIDEO"
test -s "$MAP"
test -s "$STAGE1"
test -x "$BASE/bin/ffmpeg"
cd "$RAS"
/tmp/sam3d-local/bin/python -u "$BASE/resume_from_cached_stage1.py" > "$BASE/full_mainv3_gpu03.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$BASE/full_mainv3_gpu03.exit_code"
exit "$rc"
