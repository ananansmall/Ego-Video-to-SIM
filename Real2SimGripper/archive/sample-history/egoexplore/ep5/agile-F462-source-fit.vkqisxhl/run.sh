#!/usr/bin/env bash
set -euo pipefail
cd /cto_studio/linzhengan/mano_ws/AGILE
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/home/linzhengan/miniconda3/envs/agile-optim/bin/python
"$py" -m py_compile "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/agile-F462-source-fit.vkqisxhl/prepare_F462.py"
"$py" "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/agile-F462-source-fit.vkqisxhl/prepare_F462.py"
"$py" tools/seq/ef3r_to_agile.py --ef3r-run "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/agile-F462-source-fit.vkqisxhl/ef3r_right" --slot 1 --seq-dir "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/agile-F462-source-fit.vkqisxhl/seq" --subsample 1 --frames 1 --out-suffix mano_right --iters 400
