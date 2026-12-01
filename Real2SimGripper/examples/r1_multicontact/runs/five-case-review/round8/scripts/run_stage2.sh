#!/usr/bin/env bash
# round8 Stage 2 physical replay entry (called by the orchestrator world.run).
# usage: run_stage2.sh <sample> <pair_dir> <output_dir>
#   sample     e.g. 456
#   pair_dir   directory holding paired_targets.npz + agile_pair_manifest.json
#   output_dir verdict/trace destination (created if missing)
set -e
SAMPLE=${1:?usage: run_stage2.sh <sample> <pair_dir> <output_dir>}
PAIR=${2:?usage: run_stage2.sh <sample> <pair_dir> <output_dir>}
OUT=${3:?usage: run_stage2.sh <sample> <pair_dir> <output_dir>}

REPO=/cto_studio/linzhengan/3d_ws/Real2SimGripper
FC=$REPO/examples/r1_multicontact/runs/five-case-review
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
CONFIG=$FC/round5/shared_stage2_config.json   # frozen shared Stage 2 policy (round5, unchanged)

mkdir -p "$OUT"
cd "$REPO"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
$PY examples/r1_multicontact/replay_multicontact.py "$PAIR" "$OUT" \
  --config "$CONFIG" --contact-policy --speed .5
echo "stage2 done sample=$SAMPLE out=$OUT"
