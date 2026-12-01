#!/bin/bash
# ep4 视频套装：四视图+右腕+合成（embodiedgen，需 sapien）×3 + 机身第一视角（egohsi3r）×3
set -x
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
EP=/cto_studio/linzhengan/home/miniconda3/envs/egohsi3r/bin/python
R=examples/r1_multicontact/runs/five-case-review/round2/regression-ep4
SRC=/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4
EG=$R/../render-pass/export_egocentric.py

$PY examples/r1_multicontact/render_multicontact.py \
  examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package \
  $R/replay-frozen --source $SRC > $R/logs/render_frozen.log 2>&1
echo "render-frozen EXIT=$?"
$EP $EG $SRC $R/replay-frozen/multicontact_trace.npz $R/replay-frozen/egocentric_body_fpv.mp4 > $R/logs/egocentric_frozen.log 2>&1
echo "egocentric-frozen EXIT=$?"

$PY examples/r1_multicontact/render_multicontact.py \
  $R/package-extended $R/replay-extended --source $SRC > $R/logs/render_extended.log 2>&1
echo "render-extended EXIT=$?"
$EP $EG $SRC $R/replay-extended/multicontact_trace.npz $R/replay-extended/egocentric_body_fpv.mp4 > $R/logs/egocentric_extended.log 2>&1
echo "egocentric-extended EXIT=$?"

$PY examples/r1_multicontact/render_multicontact.py \
  $R/package-newpair $R/replay-newpair --source $SRC > $R/logs/render_newpair.log 2>&1
echo "render-newpair EXIT=$?"
$EP $EG $SRC $R/replay-newpair/multicontact_trace.npz $R/replay-newpair/egocentric_body_fpv.mp4 > $R/logs/egocentric_newpair.log 2>&1
echo "egocentric-newpair EXIT=$?"
