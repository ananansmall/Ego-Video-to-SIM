from pathlib import Path
p=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/chair-full-luna-20261116-route-b/build_full_package.py')
s=p.read_text()
old='''south_lane = np.array([table_base[0] + 0.02, 0.25, table_base[2]])
for f in range(42, 49):
    u = (f - 42.) / 6.
    route[f] = table_base + u * (south_lane - table_base)
for f in range(49, 97):
    u = (f - 48.) / 48.
    route[f, :2] = south_lane[:2]
    route[f, 1] = table_base[1] + u * (south_lane[1] - table_base[1])
    route[f, 2] = table_base[2]
'''
new='''east_lane = np.array([table_base[0] + 0.02, table_base[1], table_base[2]])
south_lane = east_lane.copy()
south_lane[1] = 0.25
for f in range(42, 49):
    u = (f - 42.) / 6.
    route[f] = table_base + u * (east_lane - table_base)
for f in range(49, 97):
    u = (f - 48.) / 48.
    route[f, :2] = south_lane[:2]
    route[f, 1] = table_base[1] + u * (south_lane[1] - table_base[1])
    route[f, 2] = table_base[2]
'''
assert s.count(old)==1
p.write_text(s.replace(old,new))