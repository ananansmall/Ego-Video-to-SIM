#!/usr/bin/env bash
set -euo pipefail
cd "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/tmp/embodiedgen-local/bin/python -m py_compile "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-r1-bottle-contact-readback.4z9jbucj/runtime_contact_readback.py"
/tmp/embodiedgen-local/bin/python "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-r1-bottle-contact-readback.4z9jbucj/runtime_contact_readback.py" "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf/package" "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-r1-bottle-contact-readback.4z9jbucj/physics" --plan "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf/plan/ik_plan.npz" --arm-control hermite --control-window 499 520
