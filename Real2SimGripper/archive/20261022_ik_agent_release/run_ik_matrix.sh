set -e
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
test -f results/ik_agent_20261022/ik16.json
for seeds in 8 4; do
    if test ! -f results/ik_agent_20261022/ik$seeds.json; then
        CUDA_VISIBLE_DEVICES=1 /home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python -u scripts/analysis/ik_benchmark.py --seeds $seeds --output results/ik_agent_20261022/ik$seeds.json > results/ik_agent_20261022/ik$seeds.log 2>&1
    fi
done
if test ! -f results/ik_agent_20261022/convergence_probe.json; then
    CUDA_VISIBLE_DEVICES=1 /home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python -u scripts/analysis/ik_convergence_probe.py > results/ik_agent_20261022/convergence_probe.log 2>&1
fi
