#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
seq="$here/seq"
result="$here/opt_result"
test -d "$seq/object_pose/ob_in_cam"
test -f "$seq/object_pose/scaled_mesh.obj"
test -f "$seq/object_pose/ob_in_cam/000000.txt"
test -f "$seq/moge/depth/00000.png"
test -f "$seq/mask/object/00000.png"
test ! -e "$result"
mkdir -p "$(dirname "$result")"
cd /cto_studio/linzhengan/mano_ws/AGILE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1
export HO3D_MANO_ROOT=/cto_studio/linzhengan/mano_ws/AGILE/data/MANO
export DINO_MODEL_PATH=/cto_studio/linzhengan/mano_ws/GENMO/weights/dinov3-vitl16
exec /home/linzhengan/miniconda3/envs/agile-optim/bin/python tools/run_opt.py --data-dir "$seq" --result-dir "$result" --start-frame 0 --hold-interval 1 --freeze-object-scale
