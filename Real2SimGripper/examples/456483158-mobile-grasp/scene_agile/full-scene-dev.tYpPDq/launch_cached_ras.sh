#!/usr/bin/env bash
set -euo pipefail
source_repo="$1"
out="$2"
helper="$3"
map="$4"
video="$5"
vlm="$6"
mroot=/cto_studio/linzhengan/mano_ws/do-as-i-do/reconstruction
root=$(mktemp -d /tmp/ras456-cached.XXXXXX)
cp -a "$source_repo/." "$root/"
cd "$root"
ln -s "$mroot/modules" sam3
ln -s "$mroot/modules/sam-3d-objects" sam-3d-objects
mkdir -p models/SAM3 models/SAM3D
ln -s "$mroot/weights/sam3/sam3.pt" models/SAM3/sam3.pt
ln -s "$mroot/weights/sam3d_shared/hf/checkpoints" models/SAM3D/checkpoints
cp "$helper"/cached_map.py "$helper"/run_cached_ras.py .
python3 "$helper/patch_ras_overlay.py" "$root"
export RAS_FROZEN_MAP="$map" RAS_VLM_DIR="$vlm" PYTHONUNBUFFERED=1
export PYTHONPATH=.:/cto_studio/linzhengan/mano_ws/do-as-i-do/reconstruction/modules/sam3:/cto_studio/linzhengan/mano_ws/do-as-i-do/reconstruction/modules/sam-3d-objects:/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile/full-scene-dev.tYpPDq/ras_extra
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg
"$HOME/miniconda3/envs/sam3d/bin/python" run_cached_ras.py "$video" "$out"
