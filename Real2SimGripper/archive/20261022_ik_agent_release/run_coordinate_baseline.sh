set -e
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
while test ! -f results/ik_agent_20261022/experiments_complete.txt; do sleep 15; done
CUDA_VISIBLE_DEVICES=1 /home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python -u scripts/analysis/coordinate_baseline.py > results/ik_agent_20261022/coordinate.log 2>&1
CUDA_VISIBLE_DEVICES=1 /home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python -u scripts/analysis/ik_benchmark.py --seeds 16 --no-early-stop --output results/ik_agent_20261022/ik16_noearly.json > results/ik_agent_20261022/ik16_noearly.log 2>&1
date -u > results/ik_agent_20261022/all_experiments_complete.txt
