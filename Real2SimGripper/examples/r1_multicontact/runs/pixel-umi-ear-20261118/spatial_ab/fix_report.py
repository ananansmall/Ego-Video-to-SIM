from pathlib import Path
import re
base=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab')
p=base/'summarize_spatial_ab.py'
t=p.read_text()
repl={
'?Open Sourced Soon?':'"Open Sourced Soon"',
'no public implementation or model/checkpoint/data asset was available to use.':'no implementation, checkpoint, or dataset link appeared on the official paper/project page at check time; the project page says "Open Sourced Soon".',
'0?591':'0-591','F36?168':'F36-168','F43?155':'F43-155','F124?155':'F124-155','F156?168':'F156-168','F36?123':'F36-123',
'9.55?':'9.55 deg','12.03?':'12.03 deg','6.69?':'6.69 deg','11.66?':'11.66 deg','47.00?':'47.00 deg','51.04?':'51.04 deg','45?':'45 deg',
'36?168':'36-168'
}
for a,b in repl.items(): t=t.replace(a,b)
# Keep the experiment's scope and local references explicit in the report source.
t=t.replace('The public paper describes an offline whole-body solver', 'The public paper (https://arxiv.org/abs/2611.03647) describes an offline whole-body solver')
p.write_text(t)
report=base/'REPORT.md'
r=report.read_text()
for a,b in repl.items(): r=r.replace(a,b)
r=r.replace('no public implementation or model/checkpoint/data asset was available to use.', 'no implementation, checkpoint, or dataset link appeared on the official paper/project page at check time; the project page says "Open Sourced Soon".')
r=r.replace('The public paper describes an offline whole-body solver', 'The public paper (https://arxiv.org/abs/2611.03647) describes an offline whole-body solver')
report.write_text(r)
cmds='''# Exact replay and audit commands

The following are the remote commands executed on `dgx56`. Working directory was `/cto_studio/linzhengan/3d_ws/Real2SimGripper`; the environment was `/tmp/embodiedgen-local/bin/python` with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Each command redirected stdout/stderr to the named experiment log.

## A - 20 mm baseline corridor

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && /tmp/embodiedgen-local/bin/python examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/plan --plan-only > examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/plan.log 2>&1
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && /tmp/embodiedgen-local/bin/python examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/physics --plan examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/plan/ik_plan.npz > examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/physics.log 2>&1
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && /tmp/embodiedgen-local/bin/python scripts/clearance_audit.py --trace examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/physics/exec_trace.npz --package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/package --out examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/clearance --frames 36 168 --slip-limit-mm 10 > examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/clearance.log 2>&1
```

## B - 40 mm maximum feasible corridor margin

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && /tmp/embodiedgen-local/bin/python examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/plan --plan-only > examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/plan.log 2>&1
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && /tmp/embodiedgen-local/bin/python examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/physics --plan examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/plan/ik_plan.npz > examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/physics.log 2>&1
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && /tmp/embodiedgen-local/bin/python scripts/clearance_audit.py --trace examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/physics/exec_trace.npz --package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/package --out examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/clearance --frames 36 168 --slip-limit-mm 10 > examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/clearance.log 2>&1
```

Package preparation used `prepare_spatial_ab.py`, which calls `build_exit_route.corridor_lane(..., 0.04)` and `resample_lane` and writes only under this experiment directory. `summarize_spatial_ab.py` joins per-frame whole-body/object clearance with target-vs-actual pad/base errors for F36-168.
'''
(base/'COMMANDS.md').write_text(cmds)
left=[line for line in report.read_text().splitlines() if '?' in line]
print('report_question_marks',left)
print('report_path',report)
