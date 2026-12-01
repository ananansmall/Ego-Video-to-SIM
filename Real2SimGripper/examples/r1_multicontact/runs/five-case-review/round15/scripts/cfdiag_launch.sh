set -u
FC=/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review
mkdir -p $FC/round15/C-frozen
nohup bash $FC/round15/scripts/cfdiag_run456.sh > $FC/round15/C-frozen/456.launch.log 2>&1 &
echo "456_PID=$!"
nohup bash $FC/round15/scripts/cfdiag_run_ep4.sh > $FC/round15/C-frozen/ep4.launch.log 2>&1 &
echo "EP4_PID=$!"
echo LAUNCHED_$(date +%s)
