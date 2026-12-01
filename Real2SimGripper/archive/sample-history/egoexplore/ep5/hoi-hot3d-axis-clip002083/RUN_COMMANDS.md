# Reproduction commands

Host: `dgx56`. These commands read the clip and model files, then write only into this isolated audit folder.

```bash
ssh -o BatchMode=yes -o ConnectTimeout=8 -o ClearAllForwardings=yes dgx56 \
  /home/linzhengan/miniconda3/envs/gem_env/bin/python \
  /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-hot3d-axis-clip002083/decode_hot3d_mano_j0.py

ssh -o BatchMode=yes -o ConnectTimeout=8 -o ClearAllForwardings=yes dgx56 \
  /tmp/embodiedgen-local/bin/python \
  /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-hot3d-axis-clip002083/hot3d_wrist_axis_audit.py

ssh -o BatchMode=yes -o ConnectTimeout=8 -o ClearAllForwardings=yes dgx56 \
  /tmp/embodiedgen-local/bin/python \
  /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-hot3d-axis-clip002083/build_ep5_source_gate.py
```

The first command uses the existing `gem_env`, official HOT3D `MANOHandModel`, and GENMO model symlinks; it decodes all 150 source frames for both sides and tests output landmark J0 against the six-vector translation. The second audits raw transforms, exact per-frame camera extrinsics, side coverage, and train/held-out rigid mappings, including the decoded-J0 result. The third only reads existing EP5 source/physics artifacts and rebuilds the source gate report. No source file is edited by these commands.
