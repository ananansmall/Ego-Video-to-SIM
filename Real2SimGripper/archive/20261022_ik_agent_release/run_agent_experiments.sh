set -e
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
if test -f results/ik_agent_20261022/experiments_complete.txt; then exit 0; fi
while kill -0 3850651 2>/dev/null; do sleep 15; done
test -f results/ik_agent_20261022/ik16.json
test -f results/ik_agent_20261022/ik8.json
test -f results/ik_agent_20261022/ik4.json
test -f results/ik_agent_20261022/convergence_probe.json
cmp scripts/robotwin_r1_duck_grasp.py results/ik_agent_20261022/solver_before.py
git diff --exit-code -- scripts/task_config.py scripts/agentic_optimize.py scripts/agent_tools.py scripts/agentic_agent.py scripts/pipeline.py configs/duck_to_plate.json scripts/README.md
for name in robotwin_r1_duck_grasp task_config agentic_optimize agent_tools agentic_agent pipeline; do
    cp work/ik_agent_staging/scripts/$name.py scripts/$name.py
done
cp work/ik_agent_staging/duck_to_plate.json configs/duck_to_plate.json
cp work/ik_agent_staging/scripts-README.md scripts/README.md
/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python -m py_compile scripts/robotwin_r1_duck_grasp.py scripts/task_config.py scripts/agentic_optimize.py scripts/agent_tools.py scripts/agentic_agent.py scripts/pipeline.py
/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python scripts/analysis/test_ik_agent.py > results/ik_agent_20261022/checks.log 2>&1
CUDA_VISIBLE_DEVICES=1 /home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python -u scripts/analysis/agent_gt_ab.py --arm without_gt --budget 5 --output-dir results/ik_agent_20261022 > results/ik_agent_20261022/without_gt.log 2>&1
CUDA_VISIBLE_DEVICES=1 /home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python -u scripts/analysis/agent_gt_ab.py --arm with_gt --budget 5 --output-dir results/ik_agent_20261022 > results/ik_agent_20261022/with_gt.log 2>&1
CUDA_VISIBLE_DEVICES=1 /home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python -u scripts/analysis/verify_agent_candidate.py > results/ik_agent_20261022/with_gt_accurate.log 2>&1
date -u > results/ik_agent_20261022/experiments_complete.txt
