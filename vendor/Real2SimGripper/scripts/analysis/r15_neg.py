# -*- coding: utf-8 -*-
"""Re-run white-chair negative drop for 2000 steps to confirm ground rest, no rocking."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import sapien.core as sapien

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
sys.path.insert(0, str(ROOT / "examples/r1_multicontact"))
sys.path.insert(0, str(ROOT / "scripts/compat"))
import robotwin_r1_duck_grasp as rg
from replay_multicontact import (asset, add_object, resolved_supports, add_supports)

PAIR = ROOT / "examples/r1_multicontact/runs/five-case-review/round6/chairbottle/stage1-r2/pair"
OUT = ROOT / "examples/r1_multicontact/runs/five-case-review/round15/scene/chairbottle"
HALF_Z = 0.07273
meta = json.loads((PAIR / "geometry.json").read_text())

p = np.array([0.4015, -0.3344, 0.2934])

engine = sapien.Engine()
scene = rg.setup_scene(engine)
material = scene.create_physical_material(1., .9, 0.)
# no seat => negative. But add nothing else.
pose = np.eye(4)
pose[:3, 3] = p
body = add_object(scene, PAIR, "plastic_bottle", meta["objects"]["plastic_bottle"], pose, material)

zs = []
qs = []
ground_contact = 0
for k in range(2000):
    scene.step()
    pose = body.get_pose()
    zs.append(pose.p[2])
    qs.append(list(pose.q))
    for contact in scene.get_contacts():
        a, b = (body.get_entity().get_name() for body in contact.bodies)
        if "plastic_bottle" not in (a, b):
            continue
        other = b if a == "plastic_bottle" else a
        if other == "ground":
            ground_contact += 1
zs = np.array(zs)
qs = np.array(qs)
final = qs[-1]
R = Rotation.from_quat(final[[1, 2, 3, 0]])
euler = R.as_euler("xyz", degrees=True)
res = dict(
    steps=2000,
    ground_contact_steps=ground_contact,
    final_bottom_z_m=float(zs[-1] - HALF_Z),
    final_euler_deg=euler.round(3).tolist(),
    final_tilt_deg=float(np.linalg.norm(euler)),
    z_last_500_min=float(zs[-500:].min()),
    z_last_500_max=float(zs[-500:].max()),
    tail_drift_mm_last_500=float(np.max(np.abs(zs[-500:] - zs[-1])) * 1000),
    rocking_amplitude_mm=float((zs[-500:].max() - zs[-500:].min()) * 1000),
)
(OUT / "negative_white_long.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
