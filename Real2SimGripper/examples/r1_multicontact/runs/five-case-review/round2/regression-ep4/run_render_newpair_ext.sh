#!/bin/bash
set -x
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
EP=/cto_studio/linzhengan/home/miniconda3/envs/egohsi3r/bin/python
R=examples/r1_multicontact/runs/five-case-review/round2/regression-ep4
SRC=/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4
EG=$R/../render-pass/export_egocentric.py
$PY examples/r1_multicontact/render_multicontact.py $R/package-newpair-extended $R/replay-newpair-extended --source $SRC > $R/logs/render_newpair_extended.log 2>&1
echo "render-newpair-extended EXIT=$?"
$EP $EG $SRC $R/replay-newpair-extended/multicontact_trace.npz $R/replay-newpair-extended/egocentric_body_fpv.mp4 > $R/logs/egocentric_newpair_extended.log 2>&1
echo "egocentric EXIT=$?"
$EP examples/r1_multicontact/runs/five-case-review/round2/render-pass/verify_compose.py $R/replay-newpair-extended/source_and_sim.mp4 $SRC $R/replay-newpair-extended/multicontact_trace.npz $R/verification_newpair_extended.json --full --sim $R/replay-newpair-extended/four_views.mp4 > $R/logs/verify_newpair_extended.log 2>&1
echo "verify EXIT=$?"
