#!/usr/bin/env bash
set -euo pipefail
root=/cto_studio/linzhengan
data=$root/dataset/EgoExplorer/dataset/lerobot
video="$data/videos/observation.images.camera_0/chunk-000/file-002.mp4"
out=$root/3d_ws/Real2SimGripper/examples/egoexplore/ep3/full_video/ef3r
mkdir -p "$out"
cd "$root/mano_ws/EgoFound3R"
export PATH=/home/linzhengan/miniconda3/envs/sam3/bin:$PATH
export CUDA_VISIBLE_DEVICES="${GPU:-5}"
exec /home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python infer_marker_video.py --video-path "$video" --output-dir "$out" --device cuda --checkpoint "$root/mano_ws/EgoFound3R/checkpoints/EgoFound3R.pt"
