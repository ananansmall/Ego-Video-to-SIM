#!/usr/bin/env python3
"""A04 小落体检查 (round5 S2): 物体从支撑上方自由落体, 量静止后物体原点世界高度。

用法:
  python drop_test.py --pair <pair目录> --object <object_id> --support <support_id> [--drop-mm 20]

输出 JSON: rest_origin_z(静止后物体原点世界 z)、settled(是否稳定支撑接触)、
沉降帧数、支撑竖向承载证据、网格 bounds(底面相对原点偏移)。
Stage 1 落座/抓姿一律使用 rest_origin_z, 不再用网格算术 (A04 验收要求落体试验)。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "scripts"))
from cb_large_range_sim import _build_scene  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--object", required=True, help="geometry.objects key")
    parser.add_argument("--support", required=True, help="geometry.supports key")
    parser.add_argument("--drop-mm", type=float, default=20.0)
    parser.add_argument("--settle-s", type=float, default=1.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    geo = json.loads((args.pair / "geometry.json").read_text())
    obj, sup = geo["objects"][args.object], geo["supports"][args.support]
    material = None

    scene, _ = _build_scene(planar_base=False)
    scene.set_timestep(1 / 250)
    nonlocal_material = scene.create_physical_material(1., .9, 0.)
    center = np.asarray(sup["center"], float)
    yaw = float(sup.get("yaw", 0.))
    height = float(geo.get("support_height_m", .045))
    half = np.asarray(sup["half_extents"], float)
    quat = Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]]
    from cb_large_range_sim import rg
    rg.create_box(scene, sapien.Pose(p=center - [0, 0, height / 2], q=quat),
                  [*half, height / 2], color=(.55, .58, .6), name=str(args.support), is_static=True)

    collision = Path(obj.get("collision_mesh", obj["mesh"]))
    if not collision.is_absolute():
        collision = args.pair / collision
    mesh_path = Path(obj["mesh"])
    if not mesh_path.is_absolute():
        mesh_path = args.pair / mesh_path
    builder = scene.create_actor_builder()
    builder.set_physx_body_type("dynamic")
    builder.add_convex_collision_from_file(str(collision), material=nonlocal_material)
    builder.add_visual_from_file(str(mesh_path))
    body = builder.build(name=str(args.object))
    for component in body.get_components():
        if hasattr(component, "mass"):
            component.mass = float(obj["mass_kg"])

    import trimesh
    tm = trimesh.load(str(mesh_path))
    bounds_min_z = float(tm.bounds[0][2])
    bounds_max_z = float(tm.bounds[1][2])

    top = float(center[2])
    start = top + args.drop_mm / 1000. + max(0., -bounds_min_z)
    body.set_pose(sapien.Pose(p=[float(center[0]), float(center[1]), start],
                              q=[1, 0, 0, 0]))
    steps = int(args.settle_s * 250)
    rest_z = None
    rest_quat = None
    rest_tilt_deg = None
    settled_at = None
    support_impulse_total = 0.
    ground_impulse_total = 0.
    last_z = None
    stable_steps = 0
    for k in range(steps):
        scene.step()
        pose = body.get_pose()
        z = float(pose.p[2])
        support_impulse_total += sum(
            abs(float(pt.impulse[2])) for c in scene.get_contacts()
            if {c.bodies[0].get_entity().get_name(), c.bodies[1].get_entity().get_name()} == \
            {args.object, args.support}
            for pt in c.points if abs(float(pt.normal[2])) > .8)
        ground_impulse_total += sum(
            abs(float(pt.impulse[2])) for c in scene.get_contacts()
            if {c.bodies[0].get_entity().get_name(), c.bodies[1].get_entity().get_name()} == \
            {args.object, "ground"} for pt in c.points)
        if last_z is not None and abs(z - last_z) < 1e-5:
            stable_steps += 1
        else:
            stable_steps = 0
        last_z = z
        if stable_steps >= 250 and settled_at is None:  # 1 s 静止
            settled_at = k
            rest_z = z
            rest_quat = [float(v) for v in pose.q]
            rest_tilt_deg = float(np.degrees(np.arccos(np.clip(
                float(Rotation.from_quat(np.array(rest_quat)[[1, 2, 3, 0]]).apply([0., 0., 1.]) @ np.array([0., 0., 1.])), -1., 1.))))
            break
    if rest_z is None:
        rest_z = last_z
        _final = body.get_pose()
        rest_quat = [float(v) for v in _final.q]
        rest_tilt_deg = float(np.degrees(np.arccos(np.clip(
            float(Rotation.from_quat(np.array(rest_quat)[[1, 2, 3, 0]]).apply([0., 0., 1.]) @ np.array([0., 0., 1.])), -1., 1.))))
    bottom_world = rest_z + bounds_min_z
    centre_off = (tm.bounds.mean(axis=0)).tolist()
    result = dict(
        schema="a04_drop_test_v1",
        pair=str(args.pair), object=str(args.object), support=str(args.support),
        object_mass_kg=float(obj["mass_kg"]),
        mesh_bounds_z=[bounds_min_z, bounds_max_z],
        mesh_centre_offset_xyz=[float(v) for v in centre_off],
        support_top_z=top, drop_start_z=start,
        rest_origin_z=rest_z, rest_bottom_world_z=bottom_world,
        rest_quat_wxyz=rest_quat, rest_up_tilt_deg=rest_tilt_deg,
        bottom_above_support_top_mm=(bottom_world - top) * 1000.,
        settled=bool(settled_at is not None and stable_steps >= 250),
        settle_steps=settled_at,
        support_vertical_impulse_total=float(support_impulse_total),
        ground_impulse_total=float(ground_impulse_total),
        supported_on_target=bool(support_impulse_total > 0 and ground_impulse_total <= 1e-6),
        note="rest_origin_z 为静止后物体原点世界高度; Stage 1 落座/抓姿使用此值",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["settled"] or not result["supported_on_target"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
