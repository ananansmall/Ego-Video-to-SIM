#!/usr/bin/env python3
"""Chairbottle scene construction probe (A-section, round15).

Loads the exact actor set replay_multicontact.add_supports/add_object loads for the
round6/chairbottle/stage1-r2/pair and verifies gravity, floor z=0, and loaded actors.
"""
import json
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien

REPO = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "examples/r1_multicontact"))
import replay_multicontact as rmc  # noqa: E402

PACKAGE = REPO / "examples/r1_multicontact/runs/five-case-review/round6/chairbottle/stage1-r2/pair"
OUT = Path(sys.argv[1])

meta = json.loads((PACKAGE / "geometry.json").read_text())
targets = np.load(PACKAGE / "paired_targets.npz", allow_pickle=False)
reference = np.asarray(targets["T_world_object"], dtype=float)
object_id = str(np.asarray(targets["object_ids"])[0])
supports, objects = rmc.resolved_supports(PACKAGE, meta["supports"]), meta["objects"]

scene, robot = rmc._build_scene(planar_base=True)
mat = scene.create_physical_material(1., .9, 0.)
rmc.add_supports(scene, supports, mat, float(meta.get("support_height_m", .045)))
body = rmc.add_object(scene, PACKAGE, object_id, objects[object_id], reference[0], mat)

# gravity via free fall
b = scene.create_actor_builder(); b.add_sphere_collision(radius=.02)
probe = b.build(name="probe_sph"); probe.set_pose(sapien.Pose(p=[5., 5., 1.]))
zs = []
for _ in range(20):
    scene.step(); zs.append(probe.get_pose().p[2])
zs = np.array(zs); t = scene.get_timestep() * np.arange(20)
g_z = float(-2 * np.polyfit(t, zs, 2)[0])
# floor
b2 = scene.create_actor_builder(); b2.add_sphere_collision(radius=.05)
p2 = b2.build(name="p2"); p2.set_pose(sapien.Pose(p=[-4., -4., 3.]))
for _ in range(250 * 3):
    scene.step()

rep = {
    "free_fall_accel_z_m_s2": g_z,
    "gravity_unit_minusZ_near_9_81": bool(abs(g_z - 9.81) < 0.1),
    "floor_bottom_z": float(p2.get_pose().p[2] - .05),
    "floor_at_z0": bool(abs(float(p2.get_pose().p[2] - .05)) < .002),
    "actors": sorted({a.get_name() for a in scene.get_all_actors()}),
    "object_id": object_id,
    "geometry_objects": list(meta["objects"].keys()),
    "geometry_supports": [k for k in meta["supports"].keys()],
    "object_F0_pose_p": np.round(reference[0, :3, 3], 4).tolist(),
    "support_center": {k: np.round(v["center"], 4).tolist() for k, v in meta["supports"].items()},
    "support_collision_mesh": {k: v.get("collision_mesh") for k, v in meta["supports"].items()},
    "source_video_sha256": meta.get("source_video_sha256"),
    "source_registration": meta.get("source_registration",
                                    "contact-anchored diagnostic; source camera registration NOT verified"),
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "construction.json").write_text(json.dumps(rep, indent=2) + "\n")
print(json.dumps(rep, indent=2))
