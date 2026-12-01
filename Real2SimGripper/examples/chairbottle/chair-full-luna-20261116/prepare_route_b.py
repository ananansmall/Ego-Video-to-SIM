from pathlib import Path
import shutil
root=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
source=root/'examples/chairbottle/chair-full-luna-20261116/build_full_package.py'
attempt=root/'examples/chairbottle/chair-full-luna-20261116-route-b'
attempt.mkdir(parents=True,exist_ok=True)
s=source.read_text()
s=s.replace('ATTEMPT = ROOT / "examples/chairbottle/chair-full-luna-20261116"',
            'ATTEMPT = ROOT / "examples/chairbottle/chair-full-luna-20261116-route-b"')
old='''# Use the verified F0 tabletop and F198 wooden-seat anchors. This segment is
# source-timed and contact-anchored; its in-between object poses are not camera registered.
for f in range(42, 151):
    u = smooth((f - 42) / (150. - 42.))
    Tobj[f] = start_object.copy()
    Tobj[f, :3, 3] = ((1. - u) * start_object[:3, 3] + u * wood_object[:3, 3])
    Tobj[f, 2, 3] += 0.060 * (1. - u) + 0.080 * np.sin(np.pi * u)
    Tpad[f] = Tobj[f] @ pad_from_obj
'''
new='''# Keep the initial grip transform fixed. Ramp the tabletop lift from F37 to F42,
# then interpolate the complete object pose to the verified F198 wood anchor.
for f in range(37, 43):
    lift = smooth((f - 36.) / 6.)
    Tobj[f] = start_object.copy()
    Tobj[f, 2, 3] += 0.060 * lift
    Tpad[f] = Tobj[f] @ pad_from_obj
lifted_start = start_object.copy()
lifted_start[2, 3] += 0.060
for f in range(42, 151):
    u = smooth((f - 42.) / (150. - 42.))
    Tobj[f] = interp_pose(lifted_start, wood_object, u)
    Tobj[f, 2, 3] += 0.080 * np.sin(np.pi * u)
    Tpad[f] = Tobj[f] @ pad_from_obj
'''
assert s.count(old)==1
s=s.replace(old,new)
old='''route = np.zeros((592, 3), dtype=float)
table_base = np.asarray(table_plan["base_se2"][0], dtype=float)
wood_base = np.asarray(second["base_reference_se2"][0], dtype=float)
route[:42] = table_base
delta_yaw = (wood_base[2] - table_base[2] + np.pi) % (2 * np.pi) - np.pi
for f in range(42, 151):
    u = smooth((f - 42.) / 108.)
    route[f, :2] = table_base[:2] + u * (wood_base[:2] - table_base[:2])
    route[f, 2] = table_base[2] + u * delta_yaw
route[151:216] = wood_base
route[216:] = second["base_reference_se2"]
'''
new='''route = np.zeros((592, 3), dtype=float)
table_base = np.asarray(table_plan["base_se2"][0], dtype=float)
wood_base = np.asarray(second["base_reference_se2"][0], dtype=float)
route[:42] = table_base
delta_yaw = (wood_base[2] - table_base[2] + np.pi) % (2 * np.pi) - np.pi
# Clear the wood chair on its east side, move south to the proven stance lane,
# then approach the verified wood base station from south.
south_lane = np.array([table_base[0] + 0.02, 0.25, table_base[2]])
for f in range(42, 49):
    u = (f - 42.) / 6.
    route[f] = table_base + u * (south_lane - table_base)
for f in range(49, 97):
    u = (f - 48.) / 48.
    route[f, :2] = south_lane[:2]
    route[f, 1] = south_lane[1] + u * (0.25 - table_base[1])
    route[f, 2] = table_base[2]
for f in range(97, 151):
    u = (f - 96.) / 54.
    route[f, :2] = south_lane[:2] + u * (wood_base[:2] - south_lane[:2])
    route[f, 2] = table_base[2] + u * delta_yaw
route[151:216] = wood_base
route[216:] = second["base_reference_se2"]
'''
assert s.count(old)==1
s=s.replace(old,new)
s=s.replace('''{"event_id": "wood_drop", "source_window": [156, 168], "request_frame": 156,
     "support_actor_id": "table", "object_actor_id": "case"},''',
'''{"event_id": "wood_drop", "source_window": [156, 168], "request_frame": 156,
     "seat_frame_source": 198, "support_actor_id": "table", "object_actor_id": "case",
     "source_actor_id": "plastic bottle_inst0"},''')
s=s.replace('''{"event_id": "wood_regrasp", "source_window": [222, 228],
     "support_actor_id": "table", "object_actor_id": "case"},''',
'''{"event_id": "wood_regrasp", "source_window": [222, 228],
     "support_actor_id": "table", "object_actor_id": "case",
     "source_actor_id": "plastic bottle_inst0"},''')
s=s.replace('''{"event_id": "white_drop", "source_window": [570, 576], "request_frame": 570,
     "support_actor_id": "chair", "object_actor_id": "case"},''',
'''{"event_id": "white_drop", "source_window": [570, 576], "request_frame": 570,
     "support_actor_id": "chair", "object_actor_id": "case",
     "source_actor_id": "plastic bottle_inst0"},''')
assert 'chair-full-luna-20261116-route-b' in s
out=attempt/'build_full_package.py'
out.write_text(s)
shutil.copy2(root/'examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py',attempt/'replay_multicycle.py')
print(out)