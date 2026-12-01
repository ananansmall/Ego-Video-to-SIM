from pathlib import Path
base=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab')
old='The official Pixel-UMI project page currently says "Open Sourced Soon"; no implementation, checkpoint, or dataset link appeared on the official paper/project page at check time; the project page says "Open Sourced Soon".'
new='The official Pixel-UMI page says "Open Sourced Soon"; at check time the official paper/project page linked no implementation, checkpoint, or dataset. Project page: https://pixel-robot.com/pixel-umi/. Related Pixel system paper: https://arxiv.org/abs/2611.03648.'
for fn in ('REPORT.md','summarize_spatial_ab.py'):
 p=base/fn;t=p.read_text().replace(old,new).replace('2.49?','2.49 deg').replace('not measured mm','n/a (no slip estimate)');p.write_text(t)
print('cleanup complete')
