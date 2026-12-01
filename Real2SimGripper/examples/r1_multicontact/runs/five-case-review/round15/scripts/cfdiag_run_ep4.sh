#!/bin/bash
# C-frozen ep4: physical replay with round11 physonly frozen config -> independent dir
set -u
R=/cto_studio/linzhengan/3d_ws/Real2SimGripper
FC=$R/examples/r1_multicontact/runs/five-case-review
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
RUN=$R/examples/r1_multicontact/replay_multicontact.py
PAIR=$FC/round13/ep4/pair
OUT=$FC/round15/C-frozen/ep4
CFG=$FC/round11/shared_stage2_config_round11_physonly.json
mkdir -p "$OUT"
sha256sum "$PAIR/paired_targets.npz" "$PAIR/geometry.json" "$PAIR/agile_pair_manifest.json" "$RUN" "$CFG" > "$OUT/input-hashes.txt"
echo "START $(date +%s)"
time OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" "$RUN" "$PAIR" "$OUT" --config "$CFG" --contact-policy --speed .5 > "$OUT/run.log" 2>&1
echo "REPLAY_RC=$?"
echo "END $(date +%s)"
ls -la "$OUT"
