from pathlib import Path
p=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/COMMANDS.md')
s=p.read_text()
extra='''

## Package preparation and metrics join

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && /tmp/embodiedgen-local/bin/python -u examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/prepare_spatial_ab.py
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && /tmp/embodiedgen-local/bin/python -u examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/summarize_spatial_ab.py
```
'''
if '## Package preparation and metrics join' not in s:p.write_text(s+extra)
print('commands appended')
