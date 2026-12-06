import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from sapien import Pose

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from pipeline.agent3.stage2 import replay_multicontact as r1
from pipeline.validate_mobile_suite import digest

BASE = ROOT / 'outputs/experiments/observed-hand-object-20261204'
PACKAGE = BASE / 'wood-station-20261205/continuous/episode/frozen/package'
TRACE = BASE / 'wood-station-20261205/continuous/physics/multicontact_trace.npz'
PAIR = PACKAGE / 'paired_targets.npz'
BASELINE = BASE / 'wood-grasp-20261205/grasp-with-headroom.json'
OUT = Path(__file__).resolve().parent
PAD_FORWARD = float(r1.rg.PAD_FWD)


def section_contacts(mesh, center, close_axis, z):
    section = mesh.section(plane_origin=[0., 0., z], plane_normal=[0., 0., 1.])
    if section is None:
        return None
    points = np.concatenate(section.discrete)[:, :2]
    polygon = points[ConvexHull(points).vertices]
    c = np.asarray(close_axis[:2], float)
    c /= np.linalg.norm(c)
    p = np.asarray(center[:2], float)
    hits = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = b - a
        matrix = np.column_stack((c, -edge))
        if abs(float(np.linalg.det(matrix))) < 1e-10:
            continue
        t, u = np.linalg.solve(matrix, a - p)
        if -1e-7 <= u <= 1. + 1e-7:
            hits.append((float(t), np.array([*(p + t*c), z])))
    if len(hits) < 2:
        return None
    hits.sort(key=lambda item: item[0])
    contacts = np.array([hits[0][1], hits[-1][1]])
    try:
        _, _, face_ids = mesh.nearest.on_surface(contacts)
    except Exception:
        d = np.linalg.norm(mesh.triangles_center[:, None] - contacts[None, :], axis=2)
        face_ids = d.argmin(axis=0)
    normals = np.asarray(mesh.face_normals)[face_ids]
    expected = np.array([-c, c])
    horizontal = normals[:, :2] / np.linalg.norm(normals[:, :2], axis=1)[:, None]
    align = np.einsum('ij,ij->i', horizontal, expected)
    return dict(width_mm=float((hits[-1][0] - hits[0][0]) * 1000),
                points_mm=(contacts * 1000).tolist(), normals=normals.tolist(),
                normal_alignment=align.tolist(), min_normal_alignment=float(align.min()))


def solve_ik(model, link_index, root_T, world_pad, q, mask, limits):
    world_link = world_pad.copy()
    world_link[:3, 3] -= PAD_FORWARD * world_pad[:3, 0]
    base_link = np.linalg.inv(root_T) @ world_link
    quat = Rotation.from_matrix(base_link[:3, :3]).as_quat()
    target = Pose(base_link[:3, 3], quat[[3, 0, 1, 2]])
    q1, ok, _ = model.compute_inverse_kinematics(
        link_index, target, q, mask, eps=1e-5, max_iterations=1500, dt=0.1, damp=1e-5)
    if not ok:
        return q1, False, dict(pos_mm=float('inf'), rot_deg=float('inf'), joint_margin_deg=float('-inf'))
    model.compute_forward_kinematics(q1)
    achieved = root_T @ model.get_link_pose(link_index).to_transformation_matrix()
    achieved[:3, 3] += PAD_FORWARD * achieved[:3, 0]
    pos = float(np.linalg.norm(achieved[:3, 3] - world_pad[:3, 3]) * 1000)
    rot = float(np.degrees(Rotation.from_matrix(world_pad[:3, :3].T @ achieved[:3, :3]).magnitude()))
    controlled = np.flatnonzero(mask)
    margin = float(np.degrees(np.min(np.r_[q1[controlled] - limits[controlled, 0],
                                           limits[controlled, 1] - q1[controlled]])))
    return q1, True, dict(pos_mm=pos, rot_deg=rot, joint_margin_deg=margin)


def main():
    baseline = json.loads(BASELINE.read_text())
    geometry = json.loads((PACKAGE / 'geometry.json').read_text())
    pair = np.load(PAIR, allow_pickle=False)
    trace = np.load(TRACE, allow_pickle=False)
    mesh_path = PACKAGE / geometry['objects']['plastic_bottle']['collision_mesh']
    mesh = trimesh.load_mesh(mesh_path, process=False)

    gates = json.loads((ROOT / 'configs/mobile/mobile_physics_gates.json').read_text())
    lift_gate = gates['physics_gates']['lift_clearance_mm']
    lift = np.flatnonzero(trace['initial_lift_command_rows']
                         & (trace['object_clearance_mm'] >= lift_gate))
    if not lift.size:
        raise ValueError('Capture has no initial lift that meets the physical clearance gate')
    first_lift_row = int(lift[0])
    eligible_rows = np.flatnonzero((np.arange(len(trace['source_frames'])) < first_lift_row)
                                   & trace['base_settled'] & trace['bilateral'])
    if not eligible_rows.size:
        raise ValueError('No settled bilateral capture row precedes initial lift')
    anchor_row = int(eligible_rows[-1])
    source_frame = int(trace['source_frames'][anchor_row])
    pair_rows = np.flatnonzero(pair['src_frames'] == source_frame)
    if pair_rows.size != 1:
        raise ValueError('Source frame does not map to one frozen pair row')
    pair_row = int(pair_rows[0])
    T_obj_pad = np.linalg.solve(pair['T_world_object'][pair_row], pair['T_world_pad'][pair_row])

    scene, robot = r1._build_scene()
    joints = robot.get_active_joints()
    names = [j.get_name() for j in joints]
    limits = np.asarray([j.get_limits()[0] for j in joints])
    mask = np.asarray([int(n.startswith(('right_arm_joint', 'torso_joint'))) for n in names], dtype=np.int32)
    trace_names = [str(n) for n in trace['initial_robot_joint_names']]
    q_source = np.array([trace['q_actual'][anchor_row, trace_names.index(n)] for n in names])
    model = robot.create_pinocchio_model()
    link_index = robot.find_link_by_name('right_gripper_link').get_index()
    source_base = trace['base_world_se2'][anchor_row]
    yaw = Rotation.from_quat(np.asarray(r1.rg.R1_BASE_Q)[[1, 2, 3, 0]]).as_euler('xyz')[2]
    source_root = r1.bp.se2_pose(*(source_base - np.r_[r1.rg.R1_BASE_P[:2], yaw]))
    source_root_T = source_root.to_transformation_matrix()
    world_object = trace['actual_object'][anchor_row]

    report = dict(mesh=str(mesh_path), mesh_sha256=digest(mesh_path),
                  pair_sha256=digest(PAIR), trace_sha256=digest(TRACE),
                  anchor_capture_row=anchor_row, source_frame=source_frame,
                  first_lift_capture_row=first_lift_row,
                  settled=bool(trace['base_settled'][anchor_row]),
                  bilateral=bool(trace['bilateral'][anchor_row]),
                  approach_object_local=T_obj_pad[:3, 0].tolist(),
                  closing_object_local=T_obj_pad[:3, 1].tolist(),
                  pad_center_object_mm=(1000*T_obj_pad[:3, 3]).tolist(), candidates=[])
    for degrees in (-10., -5., 0., 5., 10.):
        candidate = T_obj_pad.copy()
        candidate[:3, :3] = T_obj_pad[:3, :3] @ Rotation.from_rotvec([np.radians(degrees), 0., 0.]).as_matrix()
        contact = section_contacts(mesh, candidate[:3, 3], candidate[:3, 1], float(candidate[2, 3]))
        world_pad = world_object @ candidate
        q = q_source.copy()
        path = []
        for offset in (0.04, 0.02, 0.):
            target = world_pad.copy()
            target[:3, 3] -= offset * target[:3, 0]
            q, ok, err = solve_ik(model, link_index, source_root_T, target, q, mask, limits)
            path.append(dict(success=ok, **err))
            if not ok:
                break
        approach_ok = (len(path) == 3 and all(
            x['success'] and x['pos_mm'] <= baseline['position_budget_mm']
            and x['rot_deg'] <= baseline['orientation_budget_deg'] and x['joint_margin_deg'] >= 0
            for x in path))
        report['candidates'].append(dict(roll_about_down_deg=degrees,
            object_to_pad=candidate.tolist(), mesh_contact=contact,
            source_approach_ik=dict(eligible=bool(approach_ok), waypoints=path)))

    (OUT / 'mesh-contact-screen.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(source_frame=source_frame, anchor_capture_row=anchor_row,
        first_lift_capture_row=first_lift_row,
        approach_eligible_candidates=sum(x['source_approach_ik']['eligible'] for x in report['candidates']),
        candidates=[dict(roll_deg=x['roll_about_down_deg'], width_mm=x['mesh_contact']['width_mm'],
                        min_normal_alignment=x['mesh_contact']['min_normal_alignment'],
                        approach_eligible=x['source_approach_ik']['eligible'])
                    for x in report['candidates']]), indent=2))


if __name__ == '__main__':
    main()
