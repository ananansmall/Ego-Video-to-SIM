#!/usr/bin/env bash
set -euo pipefail
cd /cto_studio/linzhengan/mano_ws/AGILE
export PYTHONPATH=/cto_studio/linzhengan/mano_ws/AGILE
export DINO_MODEL_PATH=/cto_studio/linzhengan/mano_ws/GENMO/weights/dinov3-vitl16
export HF_HUB_OFFLINE=1
export AGILE_RENDER_MAX_PIX=190000
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=/cto_studio/linzhengan/3d_ws/Real2SimGripper
exec /home/linzhengan/miniconda3/envs/agile-optim/bin/python "$R/examples/456483158-mobile-grasp/scene_agile/refine_agile_in_scene.py" \
  --map "$R/examples/456483158-mobile-grasp/scene_agile/ras_raw.npz" \
  --geometry "$R/examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined/geometry.json" \
  --seed-aligned /cto_studio/linzhengan/mano_ws/AGILE/output/456483158/runs/opt_ef3r/aligned \
  --config /cto_studio/linzhengan/mano_ws/AGILE/output/456483158/runs/opt_ef3r/config.json \
  --phases /cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/pickplace_456483158/state_labels.json \
  --output "$R/examples/r1_multicontact/runs/five-case-review/round2/pair-fix/456/agile-fixed-v2"
