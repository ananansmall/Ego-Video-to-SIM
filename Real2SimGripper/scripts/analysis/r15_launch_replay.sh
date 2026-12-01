#!/bin/bash
# R15: run the actual runtime replay chain (contact-probe -> continuous replay)
# on the frozen round6 chairbottle pair into an independent round15 dir.
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
RUN=examples/r1_multicontact/replay_multicontact.py
PAIR=examples/r1_multicontact/runs/five-case-review/round6/chairbottle/stage1-r2/pair
OUT=examples/r1_multicontact/runs/five-case-review/round15/scene/chairbottle/replay
CFG=examples/r1_multicontact/runs/five-case-review/round11/shared_stage2_config_round11_physonly.json
mkdir -p "$OUT"
sha256sum "$PAIR/paired_targets.npz" "$PAIR/geometry.json" "$RUN" "$CFG" > "$OUT/input-hashes.txt"
echo START=$(date +%s)
time "$PY" "$RUN" "$PAIR" "$OUT" --config "$CFG" 2>&1 | tee "$OUT/run.log"
echo "REPLAY_RC=${PIPESTATUS[0]}"
echo END=$(date +%s)
