# -*- coding: utf-8 -*-
"""R15 Chairbottle A-section robot-free drop tests.

Replicates the EXACT runtime construction from replay_multicontact.py:
  - add_object()  using the actual case_collision.obj convex collider, mesh,
    texture, mass_kg.
  - resolved_supports() + add_supports() using the actual nonconvex support
    collision meshes (desk/table/chair) as static actors.
  - rg.setup_scene -> SAPIEN ground at z=0, timestep 1/250, default -Z gravity.
  - Object spawned at the pair's place pose (identity rotation, ~1mm seat clearance).

Tests per support: positive (seat holds), negative (support removed -> falls to ground).
Records first contact, normal, vertical load, final pose/tilt/drift.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import sapien.core as sapien

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
sys.path.insert(0, str(ROOT / "examples/r1_multicontact"))
sys.path.insert(0, str(ROOT / "scripts/compat"))

import robotwin_r1_duck_grasp as rg          # scene/ground/gravity primitives
from replay_multicontact import (asset, add_object, resolved_supports, add_supports)

PAIR = ROOT / "examples/r1_multicontact/runs/five-case-review/round6/chairbottle/stage1-r2/pair"
OUT = ROOT / "examples/r1_multicontact/runs/five-case-review/round15/scene/chairbottle"
HALF_Z = 0.07273            # case mesh half z (bottom at -half_z)
G = 9.81

PLACES = {
    "desk_table":         np.array([1.5015549659729004, 0.1650, 0.4923]),
    "wooden_chair":       np.array([0.8376, 0.7315, 0.3003]),
    "white_plastic_chair": np.array([0.4015, -0.3344, 0.2934]),
}
SOURCE_FRAME = {
    "desk_table": 0,
    "wooden_chair": 156,
    "white_plastic_chair": 570,
}


def make_scene():
    engine = sapien.Engine()
    scene = rg.setup_scene(engine)
    return scene


def build_support(scene, supports, material, height):
    add_supports(scene, supports, material, height)
    return scene


def step_until(scene, obj, n_steps):
    """Step and log per-step contacts + object pose; return records."""
    obj_name = obj.get_name()
    records = []
    for k in range(n_steps):
        scene.step()
        # contacts
        sup_imp = {}
        ground = 0.0
        pts = []
        for contact in scene.get_contacts():
            a, b = (body.get_entity().get_name() for body in contact.bodies)
            if obj_name not in (a, b):
                continue
            other = b if a == obj_name else a
            imp = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
            if imp <= 1e-6:
                continue
            vert = sum(abs(float(point.impulse[2])) for point in contact.points
                       if abs(float(point.normal[2])) > .8)
            for point in contact.points:
                pts.append(dict(other=other, normal=list(point.normal),
                                pos=list(point.position), impulse=list(point.impulse)))
            if other == "ground":
                ground += vert
            else:
                sup_imp[other] = sup_imp.get(other, 0.) + vert
        pose = obj.get_pose()
        records.append(dict(step=k, pos=list(pose.p), quat=list(pose.q),
                            sup_imp=sup_imp, ground=ground, pts=pts))
    return records


def summarize(tag, recs, spawn_z, top_z):
    n = len(recs)
    # first contact anywhere
    first = None
    for r in recs:
        if r["sup_imp"] or r["ground"] > 0:
            first = r
            break
    last = recs[-1]
    final_p = np.asarray(last["pos"])
    final_q = last["quat"]
    R = Rotation.from_quat(np.array(final_q)[[1, 2, 3, 0]])   # (w,x,y,z) -> (x,y,z,w)
    euler = R.as_euler("xyz", degrees=True)
    bottom = final_p[2] - HALF_Z
    # tail drift mm over last 100 steps (0.4 s)
    tail = recs[-100:]
    drift = max(np.linalg.norm(np.asarray(r["pos"]) - final_p) for r in tail) * 1000.
    motion = max(np.linalg.norm(np.asarray(r["pos"]) - final_p) for r in recs[-20:]) * 1000.
    sup_names = sorted({o for r in recs for o in r["sup_imp"]})
    ground_tot = sum(r["ground"] for r in recs)
    sup_tot = {o: sum(r["sup_imp"].get(o, 0.) for r in recs) for o in sup_names}
    first_normals = []
    if first is not None:
        seen = set()
        for r in recs[: first["step"] + 1]:
            for pt in r["pts"]:
                key = (pt["other"], tuple(round(float(x), 4) for x in pt["normal"]))
                if key not in seen:
                    seen.add(key)
                    first_normals.append(dict(other=pt["other"], normal=pt["normal"]))
    return dict(
        tag=tag,
        steps=n,
        spawn_bottom_z_m=spawn_z - HALF_Z,
        first_contact_step=first["step"] if first is not None else None,
        first_contact_support=list(first["sup_imp"].items()) if first else [],
        first_contact_ground=bool(first and first["ground"] > 0),
        first_contact_normals=first_normals[:3],
        final_bottom_z_m=float(bottom),
        support_top_z_m=float(top_z) if top_z is not None else None,
        seat_clearance_at_rest_mm=float((bottom - top_z) * 1000.) if top_z is not None else None,
        final_euler_deg=euler.round(3).tolist(),
        final_tilt_deg=float(np.linalg.norm(euler)),
        tail_drift_mm_last_04s=float(drift),
        tail_motion_mm_last_20steps=float(motion),
        supports_with_contact=sup_names,
        total_vertical_impulse_zs=sup_tot,
        total_ground_impulse_z=float(ground_tot),
    )


def run_drop(spawn_p, include_support=True, top_z=None):
    scene = make_scene()
    material = scene.create_physical_material(1., .9, 0.)
    supports, objects = resolved_supports(PAIR, meta["supports"]), meta["objects"]
    if include_support:
        add_supports(scene, supports, material, float(meta.get("support_height_m", .045)))
    # object at place pose, identity orientation
    pose = np.eye(4)
    pose[:3, 3] = spawn_p
    body = add_object(scene, PAIR, "plastic_bottle", objects["plastic_bottle"], pose, material)
    # settle
    recs = step_until(scene, body, 750)
    return recs


def main():
    global meta
    meta = json.loads((PAIR / "geometry.json").read_text())
    result = {}
    for name, p in PLACES.items():
        seat_top = {
            "desk_table": 0.41864,
            "wooden_chair": 0.22653,
            "white_plastic_chair": 0.21941,
        }[name]
        recs_pos = run_drop(p, include_support=True, top_z=seat_top)
        result[name + "_positive"] = summarize(name + "_positive", recs_pos, p[2], seat_top)
        recs_neg = run_drop(p, include_support=False, top_z=None)
        result[name + "_negative"] = summarize(name + "_negative", recs_neg, p[2], None)
    (OUT / "drops.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
