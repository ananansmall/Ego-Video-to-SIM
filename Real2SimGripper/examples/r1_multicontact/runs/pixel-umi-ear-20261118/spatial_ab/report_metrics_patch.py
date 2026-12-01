from pathlib import Path
base=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab')
for fn in ('REPORT.md','summarize_spatial_ab.py'):
 p=base/fn;t=p.read_text()
 t=t.replace('- Cached sample: Chairbottle exit-route C, source frames 0-591, 250 Hz physics clock, existing R1 WBC/PhysX runner.', '- Cached sample: Chairbottle exit-route C, source frames 0-591, 250 Hz physics clock, existing R1 WBC/PhysX runner. Both fresh replays executed 592 frames / 4,933 physics substeps (19.732 s).')
 t=t.replace('| Collision frames, F36-168 | 40 | 12 |', '| Collision frames, F36-168 | 40 | 12 |\n| Full-run robot/furniture contact frames | 463 | 435 |')
 t=t.replace("Both runs exceed the middle torso's 45 deg limit (A 47.00 deg, B 51.04 deg);", "Both runs exceed the middle torso's 45 deg limit (A 47.00 deg, B 51.04 deg), and the other torso axes exceed their 35/18 deg limits too;")
 p.write_text(t)
print('report updated')
