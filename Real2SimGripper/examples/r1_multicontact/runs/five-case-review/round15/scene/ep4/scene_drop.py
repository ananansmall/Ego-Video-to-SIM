#!/usr/bin/env python3
"""A04/A 节场景交接落体试验 (round15 scene).

用与回放运行时完全相同的构造方式 (examples/r1_multicontact/replay_multicontact.py
的 add_supports / add_object) 逐个加载实际碰撞体, 做无机器人自由落体正例,
以及移开承重体的负例 (object falls to z=0 ground). 记录首接触、法向、竖向承重、
末态倾角与漂移. 每个样本独立目录, 只读输入 pair, 不写源输入.

env: embodiedgen python (sapien.core)
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
SCR = ROOT / "scripts"
sys.path.insert(0, str(SCR))
from cb_large_range_sim import _build_scene, rg  # noqa: E402


def asset(package, name):
    p = Path(name)
    return p if p.is_absolute() else package / p


def resolved_supports(package, supports):
    return {name: {**data, **{field: str(asset(package, data[field]))
                             for field in ("collision_mesh", "visual_mesh") if field in data}}
            for name, data in supports.items()}


def build_object(scene, package, object_id, data, pose, material, name_tag):
    mesh = asset(package, data["mesh"])
    collision = asset(package, data.get("collision_mesh", data["mesh"]))
    builder = scene.create_actor_builder()
    builder.set_physx_body_type("dynamic")
    if collision.suffix.lower() == ".obj":
        builder.add_convex_collision_from_file(str(collision), material=material)
    else:
        builder.add_multiple_collisions_from_file(str(collision))
    vis = None
    if data.get("texture"):
        vis = rg._textured_render_material(str(asset(package, data["texture"])))
    builder.add_visual_from_file(str(mesh), material=vis if vis else None)
    body = builder.build(name=str(name_tag))
    body.set_pose(sapien.Pose(p=pose[:3, 3],
                q=Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]))
    for component in body.get_components():
        if hasattr(component, "mass"):
            component.mass = float(data["mass_kg"])
    return body


def build_support(scene, package, name, data, material, height):
    if "collision_mesh" in data:
        builder = scene.create_actor_builder()
        builder.add_nonconvex_collision_from_file(str(data["collision_mesh"]), material=material)
        if "visual_mesh" in data:
            builder.add_visual_from_file(str(data["visual_mesh"]))
        body = builder.build_static(name=str(name))
        return body
    center = np.asarray(data["center"], dtype=float)
    yaw = float(data.get("yaw", 0.))
    quat = Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]]
    rg.create_box(scene, sapien.Pose(p=center - [0, 0, height / 2], q=quat),
                  [*data["half_extents"], height / 2], color=(.55, .58, .6),
                  name=str(name), is_static=True)
    return scene.find_actor_by_name(str(name)) if hasattr(scene, "find_actor_by_name") else None


def drop_on_support(scene, body, start_pose, support_name, drop_mm, settle_s,
                    object_name, support_names, get_contact_names):
    """Free-fall body from start_pose over the support; measure contact provenance."""
    body.set_pose(start_pose)
    steps = int(settle_s * 250)
    rest = None
    first_contact_step = None
    first_contact_pair = None
    first_contact_normal = None
    support_impulse = {n: 0.0 for n in support_names}
    ground_impulse = 0.0
    other_impulse = 0.0
    last_pose = start_pose
    stable = 0
    rest_quat = None
    zhist = []
    xyhist = []
    for k in range(steps):
        scene.step()
        pose = body.get_pose()
        zhist.append(float(pose.p[2]))
        xyhist.append([float(pose.p[0]), float(pose.p[1])])
        contacts = scene.get_contacts()
        vsum = 0.0
        for c in contacts:
            a, b = (bd.get_entity().get_name() for bd in c.bodies)
            other = None
            if a == object_name:
                other = b
            elif b == object_name:
                other = a
            if other is None:
                continue
            for pt in c.points:
                imp_norm = float(np.linalg.norm(pt.impulse))
                if imp_norm <= 1e-6:
                    continue
                vsum += imp_norm
                nz = float(pt.normal[2])
                if abs(nz) > .8:
                    if other in support_names:
                        support_impulse[other] += abs(float(pt.impulse[2]))
                    elif other == "ground":
                        ground_impulse += abs(float(pt.impulse[2]))
                    else:
                        other_impulse += abs(float(pt.impulse[2]))
                if first_contact_step is None:
                    first_contact_step = k
                    first_contact_pair = other
                    first_contact_normal = [float(v) for v in pt.normal]
        if first_contact_step is not None and first_contact_pair is None:
            pass
        p0 = np.asarray(last_pose.p, float)
        p1 = np.asarray(pose.p, float)
        if np.linalg.norm(p1 - p0) < 1e-6 and k > steps // 2:
            stable += 1
        else:
            stable = 0
        last_pose = pose
        if stable >= 250:  # 1s static
            rest = pose
            rest_quat = [float(v) for v in pose.q]
            break
    if rest is None:
        rest = last_pose
        rest_quat = [float(v) for v in last_pose.q]
    # tilt: up vector vs world z
    up = Rotation.from_quat(np.array(rest_quat)[[1, 2, 3, 0]]).apply([0., 0., 1.])
    tilt = float(np.degrees(np.arccos(np.clip(float(up @ np.array([0., 0., 1.])), -1., 1.))))
    # tail drift: last 20 steps displacement of body origin
    # re-simulate tail drift to measure (positions after settle are not retained); instead
    # approximate by re-running simulation after first settle within the window is complex.
    # We do a second focused tail measurement here using the remaining sim.
    # tail drift: last 0.5 s (125 steps) of body origin max displacement
    tail_z = zhist[-125:]
    tail_xy = np.asarray(xyhist[-125:])
    tail_xy_drift_mm = float(np.max(np.linalg.norm(tail_xy - tail_xy[-1], axis=1))) * 1000.
    tail_z_range_mm = float(np.max(tail_z) - np.min(tail_z)) * 1000.
    body_origin_z_range_mm = float(np.max(zhist) - np.min(zhist)) * 1000.
    return dict(rest_origin_xyz=[float(v) for v in rest.p],
                rest_quat_wxyz=rest_quat,
                rest_tilt_deg=tilt,
                first_contact_step=int(first_contact_step) if first_contact_step is not None else None,
                first_contact_pair=first_contact_pair,
                first_contact_normal=first_contact_normal,
                support_impulse_Ns={k: float(v) for k, v in support_impulse.items()},
                ground_impulse_Ns=float(ground_impulse),
                other_impulse_Ns=float(other_impulse),
                total_steps=steps,
                tail_0p5s_xy_drift_mm=tail_xy_drift_mm,
                tail_0p5s_z_range_mm=tail_z_range_mm,
                body_origin_z_range_mm=body_origin_z_range_mm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=Path, required=True)
    ap.add_argument("--object", required=True)
    ap.add_argument("--support", required=True)
    ap.add_argument("--pose-frame", type=int, default=0, help="pair index (row) whose T_world_object is the spawn pose")
    ap.add_argument("--drop-mm", type=float, default=10.0)
    ap.add_argument("--settle-s", type=float, default=1.5)
    ap.add_argument("--negative", action="store_true", help="remove support -> object should fall to ground")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    geo = json.loads((args.pair / "geometry.json").read_text())
    obj = geo["objects"][args.object]
    supports = resolved_supports(args.pair, geo["supports"])
    if args.support not in supports:
        raise SystemExit(f"support {args.support} not in geometry")
    height = float(geo.get("support_height_m", .045))
    material = None

    scene, _ = _build_scene(planar_base=False)
    scene.set_timestep(1 / 250)
    mat = scene.create_physical_material(1., .9, 0.)

    support_names = list(supports.keys()) if not args.negative else []
    for name in support_names:
        build_support(scene, args.pair, name, supports[name], mat, height)

    # spawn pose from pair T_world_object at requested row
    targets = np.load(args.pair / "paired_targets.npz", allow_pickle=False)
    T = np.asarray(targets["T_world_object"])[args.pose_frame]
    support_id = str(np.asarray(targets["support_ids"])[args.pose_frame])
    top = None
    d = supports[args.support]
    if "collision_mesh" in d:
        # top z from mesh bounds via trimesh (same as probe_scene_floor approach)
        import trimesh
        mm = trimesh.load(str(d["collision_mesh"]), force="mesh", process=False)
        top = float(mm.bounds[1][2])
    else:
        top = float(np.asarray(d["center"])[2])
    # drop start: SMALL drop from the source-confirmed rest pose (docs/23: 用实际落点和源姿态).
    # The object at its source row already rests on the support, so lift it by drop_mm only.
    # Do NOT use the top of the whole furniture collision mesh (chair backrest etc), which
    # would over-lift the object and create non-representative tumbling.
    import trimesh
    colt = trimesh.load(str(asset(args.pair, obj.get("collision_mesh", obj["mesh"]))),
                        force="mesh", process=False)
    bminz = float(colt.bounds[0][2])
    start_z = float(T[2, 3]) + args.drop_mm / 1000.
    start = sapien.Pose(p=[float(T[0, 3]), float(T[1, 3]), start_z],
                        q=[1, 0, 0, 0])
    body = build_object(scene, args.pair, args.object, obj, T, mat, args.object)
    body.set_pose(start)

    result = drop_on_support(scene, body, start, args.support, args.drop_mm,
                             args.settle_s, args.object, support_names, None)
    result.update(schema="a04_scene_handoff_drop_v1",
                  pair=str(args.pair), object=args.object, support=args.support,
                  negative=bool(args.negative), pose_frame=args.pose_frame,
                  support_top_z=top, drop_start_z=start_z,
                  object_collider_bounds_z=[float(bminz), float(colt.bounds[1][2])],
                  support_height_m=height,
                  spawn_world_obj_T=np.asarray(T).round(6).tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    sys.exit(0)


if __name__ == "__main__":
    main()
