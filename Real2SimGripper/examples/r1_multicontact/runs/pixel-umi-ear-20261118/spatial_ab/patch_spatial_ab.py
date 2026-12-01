from pathlib import Path
p=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/summarize_spatial_ab.py')
t=p.read_text()
t=t.replace('The larger planned margin did not improve the physical outcome: B contacted earlier and still reached near-zero measured clearance. Both runs pass the collision-free part F36?123, then fail the whole-body geometry gate in F124?155; B\'s first two contacts occur at F124/F126, while A\'s begin at F128.', 'B reduced the audited furniture-contact frame count from 40 to 12, but shifted the first collision four frames earlier (F128 to F124) and did not create meaningful clearance: both minima remain below 0.1 mm. Both runs pass F36?123, then fail the whole-body geometry gate in F124?155; B contacts at F124/F126, while A starts at F128.')
t=t.replace("(OUT/'REPORT.md').write_text(report.format(**vals))", "report=report.replace('{a_release_slip:.2f}', 'not measured').replace('{b_release_slip:.2f}', f\"{vals['b_release_slip']:.2f}\")\n(OUT/'REPORT.md').write_text(report.format(**vals))")
p.write_text(t)
cmds='''# Reproduction commands

All commands ran from `/cto_studio/linzhengan/3d_ws/Real2SimGripper` on `dgx56`; each process used `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and `/tmp/embodiedgen-local/bin/python`.

## A ? 20 mm baseline corridor

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/tmp/embodiedgen-local/bin/python examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/plan --plan-only
/tmp/embodiedgen-local/bin/python examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/physics --plan examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/plan/ik_plan.npz
/tmp/embodiedgen-local/bin/python scripts/clearance_audit.py --trace examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/physics/exec_trace.npz --package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/package --out examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A/clearance --frames 36 168 --slip-limit-mm 10
```

## B ? 40 mm maximum feasible corridor margin

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/tmp/embodiedgen-local/bin/python examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/plan --plan-only
/tmp/embodiedgen-local/bin/python examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/physics --plan examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/plan/ik_plan.npz
/tmp/embodiedgen-local/bin/python scripts/clearance_audit.py --trace examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/physics/exec_trace.npz --package examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/package --out examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/B/clearance --frames 36 168 --slip-limit-mm 10
```

Route package creation was performed by `prepare_spatial_ab.py` using `build_exit_route.corridor_lane(..., 0.04)` and `resample_lane`, writing only A/B packages under this experiment directory. `summarize_spatial_ab.py` joins full-link/object audit clearances with target-vs-actual pad/base errors for F36?168.
'''
Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/COMMANDS.md').write_text(cmds)
print('patched report generator and wrote commands')
