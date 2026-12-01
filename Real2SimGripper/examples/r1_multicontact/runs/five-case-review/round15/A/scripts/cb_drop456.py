#!/usr/bin/env python3
"""456 robotless free-fall drop test (A-section, docs/22 acceptance).

Drops the FINAL loaded collision object (convex case_metric.obj, mass 0.08 kg —
same mesh/density replay_multicontact.add_object loads) onto the FINAL loaded
static support (nonconvex table.obj / chair.obj — same add_supports load),
starting from the object's own source-confirmed pose at the chosen grip/place
frame, just above the support.

Records per-phase:
  - object bottom vs support-top clearance at drop start and after settling
  - first contact frame, contact point, contact normal
  - vertical (support-only) carrying impulse vs ground impulse
  - final tilt (deg) and tail drift (mm over last 40 ms)
Negative: same drop with the support removed -> falls to ground (z≈0).
"""
import argparse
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


def resolve_package(arg):
    p = Path(arg)
    if p.is_absolute():
        return p
    if arg.startswith("examples/"):
        return REPO / p
    return REPO / p


def build_support(scene, supports, material, height):
    rmc.add_supports(scene, supports, material, height)


def object_bottom_offset(obj_data, package):
    import trimesh
    m = trimesh.load(str(package / obj_data["collision_mesh"]), force="mesh", process=False)
    return float(m.bounds[0][2]), float(m.bounds[1][2])


def rotated_lowest_vertex(obj_data, package, pose):
    """True world-z of the lowest mesh vertex under the pose rotation."""
    import trimesh
    m = trimesh.load(str(package / obj_data["collision_mesh"]), force="mesh", process=False)
    R = Rotation.from_quat(np.array(pose.q)[[1, 2, 3, 0]]).as_matrix()
    verts = m.vertices @ R.T + np.asarray(pose.p)
    return float(verts[:, 2].min())


def drop(scene, package, obj_data, object_id, pose_4x4, support_keys, settle_s, drop_mm, height):
    """Add the object from pose_4x4 raised by drop_mm and step. support_keys is a
    list of support actor names present (empty for negative). Returns stats dict."""
    H = float(height)
    mat = scene.create_physical_material(1., .9, 0.)
    builder = scene.create_actor_builder()
    builder.set_physx_body_type("dynamic")
    collision = rmc.asset(package, obj_data["collision_mesh"])
    builder.add_convex_collision_from_file(str(collision), material=mat)
    builder.add_visual_from_file(str(rmc.asset(package, obj_data["mesh"])))
    body = builder.build(name=str(object_id))
    body.set_pose(sapien.Pose(p=pose_4x4[:3, 3] + [0, 0, drop_mm / 1000.],
                              q=Rotation.from_matrix(pose_4x4[:3, :3]).as_quat()[[3, 0, 1, 2]]))
    for comp in body.get_components():
        if hasattr(comp, "mass"):
            comp.mass = float(obj_data["mass_kg"])
    bot_off, top_off = object_bottom_offset(obj_data, package)
    start_z = float(body.get_pose().p[2])
    start_bottom = start_z + bot_off
    start_true_bottom = rotated_lowest_vertex(obj_data, package, body.get_pose())
    start_quat = body.get_pose().q
    start_up = Rotation.from_quat(np.array(start_quat)[[1, 2, 3, 0]]).apply([0., 0., 1.])

    steps = int(settle_s * 250)
    traj = []
    last_pos = np.array(body.get_pose().p)
    stable = 0
    settled_at = None
    rest = None
    first_contact = None      # (frame, z_of_body_bottom, support_name)
    contacts = []             # (frame, support_name, normal[3], impulse_z)
    for k in range(steps):
        scene.step()
        traj.append(np.array(body.get_pose().p))
        for c in scene.get_contacts():
            names = {c.bodies[0].get_entity().get_name(), c.bodies[1].get_entity().get_name()}
            if object_id not in names:
                continue
            other = next(iter(names - {object_id}))
            for pt in c.points:
                n = np.asarray(pt.normal)
                imp = np.asarray(pt.impulse)
                if abs(float(n[2])) <= .8:
                    continue
                impz = abs(float(imp[..., 2])) if imp.ndim else abs(float(np.sum(imp)))
                if first_contact is None and k > 0:
                    first_contact = (k, float(body.get_pose().p[2] + bot_off), other)
                contacts.append((k, other, [float(v) for v in n], impz))
        p = np.array(body.get_pose().p)
        if np.linalg.norm(p - last_pos) < 1e-5:
            stable += 1
        else:
            stable = 0
        last_pos = p
        if stable >= 250 and settled_at is None:
            settled_at = k
            break
    pose = body.get_pose()
    q = pose.q
    up = Rotation.from_quat(np.array(q)[[1, 2, 3, 0]]).apply([0., 0., 1.])
    tilt = float(np.degrees(np.arccos(np.clip(up @ np.array([0., 0., 1.]), -1., 1.))))
    rest_z = float(pose.p[2])
    rest_bottom = rest_z + bot_off
    rest_true_bottom = rotated_lowest_vertex(obj_data, package, pose)
    # tail drift: max position deviation over the last 40 ms (10 steps) from final
    traj = np.array(traj)
    tail = traj[-10:]
    drift = float(np.linalg.norm(tail - tail[-1:], axis=1).max()) * 1000.0  # mm

    support_impulse = sum(iz for (_, _, _, iz) in contacts)
    ground_impulse = 0.0
    support_names = set()
    for (_, other, n, iz) in contacts:
        if other == "ground":
            ground_impulse += iz
        elif other in support_keys:
            support_impulse += iz
            support_names.add(other)
    return dict(
        object=object_id, support_keys=support_keys,
        object_mass_kg=float(obj_data["mass_kg"]),
        collision_mesh=str(collision.resolve()),
        start_origin_z=start_z, start_bottom_z=start_bottom,
        start_true_bottom_z=start_true_bottom,
        start_up_tilt_deg=float(np.degrees(np.arccos(np.clip(start_up @ np.array([0., 0., 1.]), -1., 1.)))),
        settled=bool(settled_at is not None), settle_step=settled_at,
        rest_origin_z=rest_z, rest_bottom_z=rest_bottom,
        rest_true_bottom_z=rest_true_bottom,
        rest_up_tilt_deg=tilt, rest_quat_wxyz=[float(v) for v in q],
        tail_40ms_drift_mm=drift,
        first_contact=(None if first_contact is None else
                       dict(frame=first_contact[0], body_bottom_z=first_contact[1],
                            other=first_contact[2])),
        n_contacts=len(contacts),
        support_vertical_impulse_sum=float(support_impulse),
        ground_impulse_sum=float(ground_impulse),
        supported_on_support=bool(support_impulse > 1e-6 and ground_impulse <= 1e-6),
        contacts=[dict(frame=f, other=o, normal=n, impulse_z=iz) for (f, o, n, iz) in contacts[:8]],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--pair", type=str,
                    default="examples/r1_multicontact/runs/five-case-review/round13/456/pair")
    ap.add_argument("--frames", default="0,180", help="grip/place source frames")
    ap.add_argument("--drop-mm", type=float, default=20.)
    ap.add_argument("--settle-s", type=float, default=2.0)
    a = ap.parse_args()
    PACKAGE = resolve_package(a.pair)

    meta = json.loads((PACKAGE / "geometry.json").read_text())
    targets = np.load(PACKAGE / "paired_targets.npz", allow_pickle=False)
    reference = np.asarray(targets["T_world_object"], dtype=float)
    object_id = str(np.asarray(targets["object_ids"])[0])
    supports, objects = rmc.resolved_supports(PACKAGE, meta["supports"]), meta["objects"]
    H = float(meta.get("support_height_m", .045))
    # map frame -> support phase from pair
    sf = np.asarray(targets["src_frames"])
    sup_id = np.asarray(targets["support_ids"]).astype(str)
    results = {"schema": "a04b_object_drop_final_actor_v2", "pair": str(PACKAGE),
               "object": object_id, "drop_mm_m": a.drop_mm / 1000.,
               "settle_s": a.settle_s}
    phases = {}
    for fr in [int(v) for v in a.frames.split(",")]:
        i = int(np.searchsorted(sf, fr))
        support_key = str(sup_id[i])
        pose = reference[i]
        # build a fresh scene for positive case
        scene, _ = rmc._build_scene(planar_base=True)
        mat = scene.create_physical_material(1., .9, 0.)
        build_support(scene, supports, mat, H)
        pos = drop(scene, PACKAGE, objects[object_id], object_id, pose,
                   list(supports.keys()), a.settle_s, a.drop_mm, H)
        # negative: same pose, no supports
        scene2, _ = rmc._build_scene(planar_base=True)
        mat2 = scene2.create_physical_material(1., .9, 0.)
        neg = drop(scene2, PACKAGE, objects[object_id], object_id, pose, [],
                   a.settle_s, a.drop_mm, H)
        phases[f"F{fr}"] = dict(source_frame=int(fr), pair_support=support_key,
                                positive=pos, negative=neg)
    results["phases"] = phases
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "drop.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
