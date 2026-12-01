set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd)
contact="$out/contact_windows"
cd /cto_studio/linzhengan/mano_ws/AGILE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=3
python=/home/linzhengan/miniconda3/envs/agile-optim/bin/python
"$python" tools/seq/ef3r_to_agile.py --ef3r-run "$contact/ef3r_subset/slot0" --slot 0 --seq-dir "$contact/seq" --subsample 1 --out-suffix mano_left --iters 400
"$python" tools/seq/ef3r_to_agile.py --ef3r-run "$contact/ef3r_subset/slot1" --slot 1 --seq-dir "$contact/seq" --subsample 1 --out-suffix mano_right --iters 400
