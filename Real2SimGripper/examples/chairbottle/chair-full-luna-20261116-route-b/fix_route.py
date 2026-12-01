from pathlib import Path
p=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/chair-full-luna-20261116-route-b/build_full_package.py')
s=p.read_text()
old='route[f, 1] = south_lane[1] + u * (0.25 - table_base[1])'
new='route[f, 1] = table_base[1] + u * (south_lane[1] - table_base[1])'
assert s.count(old)==1
p.write_text(s.replace(old,new))