#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
E=/cto_studio/linzhengan/mano_ws/EgoFound3R
PY=/home/linzhengan/miniconda3/envs/vggt-omega/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/linzhengan/miniconda3/envs/opentouch/bin/python "$HERE/prepare.py"
cd "$E"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}" "$PY" -u infer_marker_video.py --config configs/default.toml --checkpoint checkpoints/EgoFound3R.pt --video-path "$HERE/002088_rgb_rectified.mp4" --root-k-source external --root-k-file "$HERE/root_K.json" --output-dir "$HERE/ef3r" --device cuda --no-save-overlay
"$PY" tools/export_tracks.py --run "$HERE/ef3r"

