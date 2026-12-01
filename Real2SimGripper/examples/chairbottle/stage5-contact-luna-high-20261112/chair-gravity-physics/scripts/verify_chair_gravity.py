"""CPU-only free-bottle support check against Stage5 GLB contact geometry."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sapien.core as sapien
import trimesh
from scipy.spatial.transform import Rotation

G = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
G4 = np.eye(4); G4[:3, :3] = G


def transformed_node(scene, node):
    T, geometry_name = scene.graph[node]
    mesh = scene.geometry[geometry_name].copy()
    mesh.apply_transform(T)
    mesh.apply_transform(G4)
    return mesh


def run_case(frame, glb_path, hierarchy, out_dir):
    scene_glb = trimesh.load(glb_path, force='scene', process=False)
    names = set(scene_glb.graph.nodes_geometry)
    bottle_name = next((n for n in names if 'plastic bottle' in n.lower()), None)
    wood_name = next((n for n in names if 'wooden chair' in n.lower()), None)
    white_name = next((n for n in names if 'white plastic chair' in n.lower()), None)
    table_name = next((n for n in names if n.lower().startswith('table')), None)
    if not all((bottle_name, wood_name, white_name)):
        raise ValueError(f'{glb_path}: expected bottle + both chairs, found {sorted(names)}')

    meshes = {n: transformed_node(scene_glb, n) for n in (bottle_name, wood_name, white_name)}
    if table_name:
        meshes[table_name] = transformed_node(scene_glb, table_name)
    bottle = meshes[bottle_name]
    center = bottle.bounds.mean(0)
    local_bottle = bottle.copy().apply_translation(-center)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = out_dir / 'assets'; assets.mkdir(exist_ok=True)
    local_bottle.export(assets / f'bottle_F{frame}.obj')
    for node in (wood_name, white_name, table_name):
        if node is not None:
            meshes[node].export(assets / f'{node}.obj')

    sim = sapien.Scene()
    sim.set_timestep(1. / 250.)
    gravity = np.asarray(sim.physx_system.get_config().gravity, dtype=float)
    if not np.allclose(gravity, [0., 0., -9.81], atol=1e-6):
        raise RuntimeError(f'Unexpected SAPIEN PhysX gravity: {gravity.tolist()}')
    sim.add_ground(0.)
    material = sim.create_physical_material(1., .9, 0.)
    for node in (wood_name, white_name, table_name):
        if node is None:
            continue
        builder = sim.create_actor_builder()
        builder.add_nonconvex_collision_from_file(str(assets / f'{node}.obj'), material=material)
        builder.build_static(name=node)

    # Dynamic collision uses the convex hull of the exact frame mesh, matching
    # the R1 case body's dynamic-collision constraint. Geometry stays source-sized.
    dynamic = sim.create_actor_builder()
    dynamic.set_physx_body_type('dynamic')
    dynamic.add_convex_collision_from_file(str(assets / f'bottle_F{frame}.obj'), material=material)
    actor = dynamic.build(name='bottle')
    for component in actor.get_components():
        if hasattr(component, 'mass'):
            component.mass = .08
    actor.set_pose(sapien.Pose(p=[center[0], center[1], center[2] + .010]))

    initial = actor.get_pose().to_transformation_matrix()
    start_support = hierarchy.get('observed_support_states', [])
    source_anchor = next((x for x in start_support if x.get('source_frame') == frame), {})
    expected_support = source_anchor.get('supporter', 'unknown')
    support_actors = {wood_name: 'wooden_chair', white_name: 'white_chair'}
    if table_name:
        support_actors[table_name] = 'table'
    records = []
    first_contact = {}
    cumulative_impulse = {}
    for step in range(500):
        sim.step()
        pose = actor.get_pose().to_transformation_matrix()
        contacts = {}
        for contact in sim.get_contacts():
            a, b = (body.get_entity().get_name() for body in contact.bodies)
            if 'bottle' not in (a, b):
                continue
            other = b if a == 'bottle' else a
            impulse = sum(float(np.linalg.norm(p.impulse)) for p in contact.points)
            contacts[other] = contacts.get(other, 0.) + impulse
            if impulse > 1e-6 and other not in first_contact:
                first_contact[other] = step
            cumulative_impulse[other] = cumulative_impulse.get(other, 0.) + impulse
        R = pose[:3, :3]
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1., 1.))))
        records.append((step, step / 250., pose[0, 3], pose[1, 3], pose[2, 3], tilt,
                        contacts.get(wood_name, 0.), contacts.get(white_name, 0.),
                        contacts.get(table_name, 0.) if table_name else 0.,
                        contacts.get('ground', 0.)))

    trace = np.asarray(records, dtype=float)
    tail = trace[-125:]
    freefall_fit = np.polyfit(trace[:8, 1], trace[:8, 4], 2)
    measured_freefall_accel = float(2. * freefall_fit[0])
    final_xy = trace[-1, 2:4]
    tail_drift = np.linalg.norm(tail[:, 2:4] - final_xy, axis=1)
    tail_pose_range = float(np.linalg.norm(np.ptp(tail[:, 2:5], axis=0)))
    total = 500
    with (out_dir / f'F{frame}_trace.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('step', 'time_s', 'x_m', 'y_m', 'z_m', 'tilt_deg',
                         'wood_chair_impulse_Ns', 'white_chair_impulse_Ns',
                         'table_impulse_Ns', 'ground_impulse_Ns'))
        writer.writerows(records)

    floor_mesh = transformed_node(scene_glb, next(n for n in names if 'floor' in n.lower()))
    support_z = {support_actors[n]: dict(min_z=float(meshes[n].bounds[0, 2]),
                 p01_z=float(np.quantile(meshes[n].vertices[:, 2], .01)),
                 p05_z=float(np.quantile(meshes[n].vertices[:, 2], .05)))
                 for n in (wood_name, white_name)}
    expected_actor = (expected_support if expected_support in support_actors else
                      next((name for name, label in support_actors.items()
                            if label.replace('_', ' ') in expected_support.lower()), None))
    actual_support_contact = first_contact.get(expected_actor) if expected_actor else None
    result = dict(frame=frame, source_scene=str(glb_path), expected_support=expected_support,
        expected_support_node=expected_actor, start_center_m=center.tolist(), drop_m=.010,
        gravity_m_s2=gravity.tolist(), measured_freefall_acceleration_m_s2=measured_freefall_accel,
        timestep_s=1/250., simulated_steps=total,
        source_world_up=hierarchy.get('world_up'), floor_mesh_bounds_z=floor_mesh.bounds[:, 2].tolist(),
        native_ground_z_m=0., support_geometry_z=support_z,
        first_contact_step=first_contact,
        expected_support_first_contact_step=actual_support_contact,
        cumulative_contact_impulse_Ns=cumulative_impulse,
        final_pose_m=trace[-1, 2:5].tolist(), final_tilt_deg=float(trace[-1, 5]),
        maximum_tilt_deg=float(trace[:, 5].max()), final_0p5s_xy_drift_max_mm=float(tail_drift.max()*1000),
        final_0p5s_xyz_range_mm=tail_pose_range*1000,
        gravity_only_no_arm=True, dynamic_collision='convex hull of source bottle mesh',
        free_body_pose_writes_after_spawn=0,
        expected_support_loaded=bool(actual_support_contact is not None and cumulative_impulse.get(expected_actor, 0.) > 0))
    (out_dir / f'F{frame}_result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--v5-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    hierarchy = json.loads((args.v5_dir / 'support_hierarchy.json').read_text())
    results = []
    for frame in (198, 588):
        glb = args.v5_dir / f'final_scene_stage5_shared_F{frame:03d}.glb'
        if not glb.is_file():
            raise FileNotFoundError(glb)
        results.append(run_case(frame, glb, hierarchy, args.out))
    (args.out / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
