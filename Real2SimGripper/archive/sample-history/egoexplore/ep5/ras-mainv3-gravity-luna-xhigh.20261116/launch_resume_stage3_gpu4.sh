#!/usr/bin/env bash
set -euo pipefail
BASE=$(cd -- "$(dirname -- "$0")" && pwd)
RAS=/tmp/ras-file015.UBAoo8
export PATH="$BASE/bin:/tmp/sam3d-local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONPATH="$RAS:/tmp/pkg-sam3:/tmp/pkg-sam3d-obj:/tmp/ras-extra"
export CUDA_VISIBLE_DEVICES=4 CONDA_PREFIX=/tmp/sam3d-local CUDA_HOME=/tmp/sam3d-local
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export RAS_FROZEN_MAP="$BASE/../registration-keyframes.ruwkkg2l/ras_raw.npz"
export RAS_STAGE1_JSON="$BASE/ras_gpu03_clip_relations/scene_file-004_stage1.json"
export RAS_RESUME_OUTPUT_PATH="$BASE/ras_gpu4_stage3_resumed"
export RAS_RESUME_KEYFRAMES="$BASE/ras_gpu03_clip_relations/keyframes"
test -s "$RAS_FROZEN_MAP"
test -s "$RAS_STAGE1_JSON"
test -s "$BASE/stage2_resume_cache/dedup_masks.pkl"
command -v ninja
command -v nvcc
cd "$RAS"
rc=0
/tmp/sam3d-local/bin/python -u "$BASE/resume_from_cached_stage2.py" > "$BASE/full_stage3_gpu4.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$BASE/full_stage3_gpu4.exit_code"
exit "$rc"
