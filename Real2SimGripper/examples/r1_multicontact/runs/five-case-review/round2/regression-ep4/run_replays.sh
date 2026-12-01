#!/bin/bash
# ep4 三次物理回放（串行）：frozen（保住证据）/ extended（长尾主跑）/ newpair（修复后回归）
set -x
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
R=examples/r1_multicontact/runs/five-case-review/round2/regression-ep4

$PY examples/r1_multicontact/replay_multicontact.py \
  examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package \
  $R/replay-frozen --contact-policy --speed 0.5 \
  > $R/logs/replay_frozen.log 2>&1
echo "replay-frozen EXIT=$?"

$PY examples/r1_multicontact/replay_multicontact.py \
  $R/package-extended $R/replay-extended --contact-policy --speed 0.5 \
  > $R/logs/replay_extended.log 2>&1
echo "replay-extended EXIT=$?"

$PY examples/r1_multicontact/replay_multicontact.py \
  $R/package-newpair $R/replay-newpair --contact-policy --speed 0.5 \
  > $R/logs/replay_newpair.log 2>&1
echo "replay-newpair EXIT=$?"
