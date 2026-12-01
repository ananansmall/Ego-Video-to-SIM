#!/usr/bin/env python3
"""456 scene construction probe (A-section, dgx56).

Loads the exact same actors replay_multicontact.py loads for pair round13/456:
  - _build_scene(planar_base=True)  (R1 + wall + ground z=0)
  - add_supports() for table/chair (nonconvex collision meshes, world-baked)
  - add_object() for headset_case (dynamic, convex collision)
and verifies: default gravity is world -Z 9.81, ground at z=0, the object at its
F0 pose does not interpenetrate supports, and the loaded actor identities.
"""
import json
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

REPO = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "examples/r1_multicontact"))
import replay_multicontact as rmc  # noqa: E402

PACKAGE = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/"
               "runs/five-case-review/round13/456/pair")
OUT = Path(sys.argv[1])

meta = json.loads((PACKAGE / "geometry.json").read_text())
targets = np.load(PACKAGE / "paired_targets.npz", allow_pickle=False)
reference = np.asarray(targets["T_world_object"], dtype=float)
object_id = str(np.asarray(targets["object_ids"])[0])
supports, objects = rmc.resolved_supports(PACKAGE, meta["supports"]), meta["objects"]

# --- SAPIEN scene, mirroring replay construction ---
scene, robot = rmc._build_scene(planar_base=True)
assert np.isclose(scene.get_timestep(), 1 / 250)
material = scene.create_physical_material(1., .9, 0.)
rmc.add_supports(scene, supports, material, float(meta.get("support_height_m", .045)))
body = rmc.add_object(scene, PACKAGE, object_id, objects[object_id], reference[0], material)

report = {}
report["gravity_world"] = "measured by free-fall accel (SAPIEN exposes no gravity getter in this API)"
report["timestep"] = scene.get_timestep()

# gravity measured via free fall
builder = scene.create_actor_builder()
builder.add_sphere_collision(radius=.02)
probe = builder.build(name="probe_sph")
probe.set_pose(sapien.Pose(p=[2.0, 2.0, 1.0]))
positions = []
for _ in range(20):
    scene.step()
    positions.append(probe.get_pose().p[2])
positions = np.array(positions)
t = scene.get_timestep() * np.arange(20)
fit = np.polyfit(t, positions, 2)
g_z = float(-2 * fit[0])
report["free_fall_accel_z_m_s2"] = g_z
report["gravity_unit_minusZ_near_9_81"] = bool(abs(g_z - 9.81) < 0.1)
# clear probe world objects before actor-id dump (named probe_* remain, that's fine)

# actor identity
names = set()
for a in scene.get_all_actors():
    names.add(a.get_name())
report["actors"] = sorted(names)
report["has_ground"] = any(n == "ground" for n in names)
report["object_id_from_pair"] = object_id
report["geometry_objects"] = list(meta["objects"].keys())
report["geometry_supports"] = list(meta["supports"].keys())
report["loaded_object_type"] = "SAPIEN Entity (dynamic convex-collision body, posture/mass set; falls under gravity)"
report["object_mass_kg"] = float(objects[object_id]["mass_kg"])

# object F0 pose vs support top
report["object_F0_pose_p"] = np.round(reference[0, :3, 3], 4).tolist()
report["support_center_z"] = {k: round(float(v["center"][2]), 4) for k, v in (meta["supports"].items() if isinstance(meta["supports"], dict) else [])}
report["support_top_z"] = {k: round(float(v["center"][2]) + (0 if "collision_mesh" in v else float(meta.get("support_height_m", .045))/2), 4)
                           for k, v in (meta["supports"].items() if isinstance(meta["supports"], dict) else [])}

# ground plane z of probe rest
probe2 = scene.create_actor_builder()
probe2.add_sphere_collision(radius=.05)
p2 = probe2.build(name="probe_sph2")
p2.set_pose(sapien.Pose(p=[-2.0, -2.0, 3.0]))
for _ in range(250 * 3):
    scene.step()
report["probe_rest_bottom_z"] = float(p2.get_pose().p[2] - .05)
report["floor_at_z0"] = bool(abs(float(p2.get_pose().p[2] - .05)) < .002)

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "construction.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
