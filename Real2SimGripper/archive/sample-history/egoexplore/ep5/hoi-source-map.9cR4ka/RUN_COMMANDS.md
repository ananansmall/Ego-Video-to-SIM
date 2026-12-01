# Reproduction commands

SSH to the DGX host with the same batch-only settings used for this readback:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=8 -o ClearAllForwardings=yes dgx56
```

Run in the isolated directory:

```bash
ROOT=/cto_studio/linzhengan/3d_ws/Real2SimGripper
RUN="$ROOT/examples/egoexplore/ep5/hoi-source-map.9cR4ka"
PY=/tmp/embodiedgen-local/bin/python
cd "$RUN"
"$PY" -m py_compile build_source_map_candidates.py cb_svd_retarget.py
"$PY" build_source_map_candidates.py > source_map_run.log
sha256sum build_source_map_candidates.py cb_svd_retarget.py source_to_r1_pad_candidates.npz source_map_summary.json F509_source_both_hands_and_pad_candidates.png > artifacts.sha256
sha256sum -c artifacts.sha256
```

The generator reads the frozen `replay-oven-agile.fill-high` diagnostics, EF3R output, local-floor RAS registration, source mocap data, and `hoi-module-fixedep.4Uwlnf/hermite/exec_trace.npz`. It writes only into this isolated directory. It does not run SAPIEN or alter any reference/controller input.
