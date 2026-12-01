"""Build the ep5 R1 package v2: neck grasp from a west base station.

World: accepted metric registration (camera_mount_local_floor_1) with the scene
shift applied by scene_build (rack center -> (0, 0.30)).  The flask lies
side-lying on the oven rack, neck toward the robot; R1 grasps the neck
(27.6mm span) — the only grasp pose inside the measured execution envelope
(~0.30 m at z 1.14).  Two base stations: west of the counter for the grasp,
south-west for the release; the route rides the base_reference_se2 contract.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

REPO = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
sys.path.insert(0, str(REPO / 'examples/456483158-mobile-grasp/scene_agile'))
from prepare_full_scene import sha256  # noqa: E402
from replay_paired_scene import lrt, rg  # noqa: E402

SIM = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])
FLASK_SCALE = 0.14426009472906062
FLASK_H = 0.1443
FLASK_BODY_W = 0.079
FLASK_NECK_D = 0.0276


def ramp(frames, start, stop):
    u = np.clip((frames - start) / (stop - start), 0., 1.)
    return u * u * u * (10. + u * (-15. + 6. * u))


def pose_sequence(position, orientation):
    out = np.repeat(np.eye(4)[None], len(position), axis=0)
    out[:, :3, 3] = position
    out[:, :3, :3] = orientation
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mocap', type=Path, required=True)
    ap.add_argument('--grasp', type=Path, required=True)
    ap.add_argument('--anchors', type=Path, required=True)
    ap.add_argument('--scene-audit', type=Path, required=True)
    ap.add_argument('--scene-assets', type=Path, required=True)
    ap.add_argument('--flask-glb', type=Path, required=True)
    ap.add_argument('--video', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--sag-compensation', type=float, nargs=3, default=[0., 0., 0.],
                    metavar=('DX', 'DY', 'DZ'),
                    help='measured execution offset added to pad targets in F402-499')
    ap.add_argument('--release-drift-comp', type=float, nargs=3, default=[0., 0., 0.],
                    metavar=('DX', 'DY', 'DZ'),
                    help='measured in-hand slide (pad frame) corrected at the release pose')
    ap.add_argument('--landing-shift', type=float, nargs=2, default=[0., 0.],
                    metavar=('DX', 'DY'),
                    help='measured landing offset (world xy) applied to the release phase')
    args = ap.parse_args()
    out = args.out
    assets = args.scene_assets
    package = out / 'refined'
    package.mkdir(parents=True, exist_ok=True)

    audit = json.load(open(args.scene_audit))
    gs = json.load(open(args.grasp))
    shift = np.asarray(audit['world_shift_xy'])
    rack_top = float(audit['rack_slab_top_z'])
    counter_top = float(audit['counter_slab_top_z'])
    first, last = 303, 720
    frames = np.arange(first, last + 1)
    n = len(frames)
    fps = 29.97002997002997

    moc = np.load(args.mocap, allow_pickle=True)
    ids = moc['video_frame_index'].astype(int)
    offs = moc['video_time_offset_s'].astype(float)
    exact = 0
    row_sel = np.zeros(n, int)
    for i, f in enumerate(frames):
        cands = np.flatnonzero(np.abs(ids - f) == np.min(np.abs(ids - f)))
        j = int(cands[np.argmin(np.abs(offs[cands]))])
        if int(ids[j]) == f:
            exact += 1
        row_sel[i] = j
    origin = np.array([0., 0., -float(moc['ground_y_m'])])
    roles = list(moc['tracker_roles'])
    rw_role = roles.index('right_wrist')

    C_w = np.zeros((n, 3))
    R_w = np.zeros((n, 3, 3))
    for i in range(n):
        r = row_sel[i]
        C_w[i] = moc['tracker_position'][r, rw_role].astype(float) @ SIM.T + origin
        R_w[i] = SIM @ moc['tracker_rotation'][r, rw_role].astype(float)
    C_w[:, :2] += shift

    raw_anchors = open(args.anchors).read().rstrip()
    if raw_anchors.endswith('\\n'):
        raw_anchors = raw_anchors[:-2]
    anchors_doc = json.loads(raw_anchors)
    anchors_T = {int(a['source_frame']): np.asarray(a['T_metric_from_scaled_local'])
                 for a in anchors_doc['anchor_poses']}
    anchors = {int(a['frame']): a for a in gs['anchors']}

    # --- flask spawn: side-lying on the rack, neck toward the robot ---
    neck_xy = np.asarray(gs['initial_pose']['candidates']['side_lying_neck_fwd']['axis_xy'])
    neck_xy = neck_xy / np.linalg.norm(neck_xy)
    axis3 = np.r_[neck_xy, 0.]
    rack_center = np.asarray(audit['oven_rack']['center_xy']) + shift
    spawn_c = np.r_[rack_center, rack_top + FLASK_BODY_W / 2]
    R_spawn = np.column_stack([np.cross(axis3, [0., 0., 1.]), axis3, [0., 0., 1.]])
    neck_pt = spawn_c + (FLASK_H / 2) * axis3

    # --- release: upright on the counter at the F584 anchor ---
    rel_xy_ref = np.asarray(anchors[584]['center'])[:2] + shift
    rel_xy = rel_xy_ref + np.asarray(args.landing_shift)
    rel_c = np.r_[rel_xy, counter_top + FLASK_H / 2 + 0.0005]
    R_up = np.column_stack([np.array([1., 0., 0.]), np.array([0., 0., 1.]), np.array([0., -1., 0.])])

    # --- pad frame: straight-down approach onto the neck; the jaws close
    # horizontally and perpendicular to the flask axis ---
    x_pad = np.array([0., 0., -1.])
    y_pad = np.array([-axis3[1], axis3[0], 0.])
    if float(np.cross(x_pad, y_pad)[2] * -1) > 0:  # keep z_pad == -axis3
        y_pad = -y_pad
    z_pad = np.cross(x_pad, y_pad)
    R_pad = np.column_stack([x_pad, y_pad, z_pad])
    pad_yaw_deg = 0.0
    neck_axis_pt = np.array([neck_pt[0], neck_pt[1], spawn_c[2]])  # pad target on the neck axis

    # --- grasp-relative transform: pad center on the neck axis ---
    T_pad_g = np.eye(4)
    T_pad_g[:3, :3] = R_pad
    T_pad_g[:3, 3] = neck_axis_pt
    T_flask_g = np.eye(4)
    T_flask_g[:3, :3] = R_spawn
    T_flask_g[:3, 3] = spawn_c
    T_rel = np.linalg.inv(T_pad_g) @ T_flask_g
    R_rel = T_rel[:3, :3]

    # --- release pad pose so the flask lands upright on the counter ---
    R_place = R_up @ np.linalg.inv(R_rel)
    drift = np.asarray(args.release_drift_comp)
    rel_pad_c = rel_c - R_place @ (T_rel[:3, 3] + drift)
    # near-touch pose: flask bottom 4 mm above the counter (final press covers it)
    near_touch = rel_pad_c - np.array([0., 0., 0.004])

    # --- pad trajectory (human rhythm windows, R1-reachable geometry) ---
    R_pad_t = np.repeat(R_pad[None], n, axis=0)
    turn = ramp(frames, 499, 515)
    delta = Rotation.from_matrix(R_place @ R_pad.T)
    for i in range(n):
        R_pad_t[i] = Rotation.from_rotvec(turn[i] * delta.as_rotvec()).as_matrix() @ R_pad

    hover = neck_axis_pt + np.array([0., 0., 0.14])
    human = C_w.copy()
    human[:, 2] = np.minimum(human[:, 2], 1.20)
    sag = np.asarray(args.sag_compensation)

    p = np.zeros((n, 3))
    for i, f in enumerate(frames):
        if f < 402:
            p[i] = hover
        elif f < 412:
            p[i] = hover + ramp(np.array([f]), 402, 412)[0] * (neck_axis_pt - hover)
        elif f < 456:
            p[i] = neck_axis_pt  # jaws close F412-426 straight onto the neck
        elif f < 499:
            # lift vertically so the flask hangs clear of the rack, then pull
            # out toward the robot side.
            u1 = float(ramp(np.array([f]), 456, 472)[0])
            u2 = float(ramp(np.array([f]), 472, 499)[0])
            lift_pt = neck_axis_pt + np.array([0., 0., 0.16])
            out_pt = lift_pt + np.array([0., -0.24, -0.02])
            p[i] = (1 - u1) * neck_axis_pt + u1 * lift_pt if f < 472 else \
                (1 - u2) * lift_pt + u2 * out_pt
        elif f < 520:
            # single-gripper carry: the human hands the flask to the left hand
            # around F509; the robot continues directly toward the counter.
            u = float(ramp(np.array([f]), 499, 520)[0])
            out_pt = neck_axis_pt + np.array([0., 0., 0.16]) + np.array([0., -0.24, -0.02])
            carry_mid = np.r_[rel_xy + np.array([0., 0.14]), 1.02]
            p[i] = (1 - u) * out_pt + u * carry_mid
        elif f < 546:
            u = float(ramp(np.array([f]), 520, 546)[0])
            carry_mid = np.r_[rel_xy + np.array([0., 0.14]), 1.02]
            above_rel = np.r_[rel_xy, 0.945]
            p[i] = (1 - u) * carry_mid + u * above_rel
        elif f < 572:
            p[i] = np.r_[rel_xy, 0.945]     # hover: let the hanging flask damp out
        elif f < 590:
            u = float(ramp(np.array([f]), 572, 590)[0])
            p[i] = (1 - u) * np.r_[rel_xy, 0.945] + u * rel_pad_c
        else:
            p[i] = rel_pad_c + ramp(np.array([f]), 612, 630)[0] * np.array([0., 0.18, 0.16])
    # measured execution-offset compensation during grasp/extract
    w_comp = ramp(frames, 402, 412) * (1 - ramp(frames, 470, 499))
    p += w_comp[:, None] * sag[None]
    # vertical nudge after the neck-up turn: breaks the jaw static friction so
    # the flask settles hanging straight below the pad.
    nudge = np.sin(np.pi * ramp(frames, 520, 536))
    p[:, 2] -= 0.008 * nudge
    entry_clear = np.r_[hover[:2] + np.array([-0.10, -0.05]), 1.135]
    pre = ramp(frames, first, first + 12)
    for i in range(min(n, 12)):
        p[i] = entry_clear * (1 - pre[i]) + p[i] * pre[i]

    # --- grip: neck span ---
    closed = lrt.grasp_width_for_object(FLASK_NECK_D, squeeze=0.008)
    opened = min(0.048, max(0.034, closed + 0.011))
    if opened <= closed + 0.005:
        raise ValueError('neck grasp exceeds jaw travel: closed=%0.4f opened=%0.4f' % (closed, opened))
    grip = np.full(n, opened)
    m = (frames >= 412) & (frames < 426)
    grip[m] = opened + (closed - opened) * ramp(frames[m], 412, 426)
    grip[frames >= 426] = closed
    # post-turn settle: ease the jaw just enough for the gravity torque to
    # rotate the flask vertical (friction margin still ~2.8x the weight), then
    # re-grip for the descent and contact press.
    settle_loose = closed + 0.0006
    m3 = (frames >= 516) & (frames < 545)
    grip[m3] = closed + (settle_loose - closed) * ramp(frames[m3], 516, 520) * (1 - ramp(frames[m3], 540, 545))
    grip[(frames >= 545)] = closed
    grip = np.repeat(grip[:, None], 2, axis=1)

    states = np.zeros(n, int)
    states[(frames >= 394) & (frames < 412)] = 1
    states[(frames >= 412) & (frames < 426)] = 2
    states[(frames >= 426) & (frames < 560)] = 3
    states[(frames >= 560) & (frames < 600)] = 4
    states[frames >= 600] = 5

    target = pose_sequence(p, R_pad_t)

    # --- object reference ---
    obj = np.zeros((n, 4, 4))
    obj[:, :3, :3] = R_spawn
    u_lift = ramp(frames, 456, 499)
    for i, f in enumerate(frames):
        if f < 456:
            obj[i, :3, 3] = spawn_c
        elif f < 499:
            A = Rotation.from_matrix(R_spawn)
            B = Rotation.from_matrix(anchors_T[460][:3, :3])
            obj[i, :3, :3] = Rotation.from_rotvec(
                u_lift[i] * (B * A.inv()).as_rotvec()).as_matrix() @ R_spawn
            T = target[i] @ T_rel
            obj[i, :3, 3] = (1 - u_lift[i]) * spawn_c + u_lift[i] * T[:3, 3]
        elif f < 584:
            T = target[i] @ T_rel
            obj[i, :3, :3] = T[:3, :3]
            obj[i, :3, 3] = T[:3, 3]
        else:
            obj[i, :3, :3] = R_up
            obj[i, :3, 3] = np.r_[rel_xy_ref, counter_top + FLASK_H / 2 + 0.0005]

    # --- flask assets ---
    glb = trimesh.load(args.flask_glb, force='scene', process=False)
    parts = []
    material = None
    for node in glb.graph.nodes_geometry:
        pose, name = glb.graph[node]
        m = glb.geometry[name]
        if isinstance(m, trimesh.Trimesh) and len(m.vertices):
            parts.append(m.copy().apply_transform(pose))
            if material is None:
                material = m.visual.material
    if not parts:
        raise ValueError('flask asset has no meshes')
    flask_mesh = trimesh.util.concatenate(parts)
    flask_mesh.apply_scale(FLASK_SCALE)
    flask_mesh = trimesh.Trimesh(vertices=flask_mesh.vertices - flask_mesh.vertices.mean(0),
                                 faces=flask_mesh.faces, process=False)
    flask_mesh.export(package / 'case_metric.obj')
    try:
        col = flask_mesh.simplify_quadric_decimation(400)
    except Exception:
        col = flask_mesh
    col.export(package / 'case_collision.obj')
    texture = None
    for candidate in [material, getattr(flask_mesh.visual, 'material', None)]:
        texture = getattr(candidate, 'baseColorTexture', None) or getattr(candidate, 'image', None)
        if texture is not None:
            break
    if texture is None:
        raise ValueError('flask asset has no texture')
    texture.save(package / 'material_0.png')
    (package / 'material.mtl').write_text('newmtl material_0\nmap_Kd material_0.png\n')

    source_pad = pose_sequence(C_w, R_w)

    # --- base route: west grasp station, then south-west release station ---
    base_grasp = np.array([-0.35, 0.15])
    base_release = np.array([-0.10, -0.30])
    base_xy = np.repeat(base_grasp[None], n, axis=0)
    mb = (frames >= 490) & (frames < 572)
    detour = base_grasp + 0.5 * (base_release - base_grasp) + np.array([-0.10, -0.10])
    m1 = (frames >= 490) & (frames < 530)
    m2 = (frames >= 530) & (frames < 572)
    base_xy[m1] = base_grasp + ramp(frames[m1], 490, 530)[:, None] * (detour - base_grasp)
    base_xy[m2] = detour + ramp(frames[m2], 530, 572)[:, None] * (base_release - detour)
    base_xy[frames >= 572] = base_release
    yaw_grasp = np.arctan2(spawn_c[1] - base_grasp[1], spawn_c[0] - base_grasp[0]) - np.pi / 2
    yaw_release = np.arctan2(rel_c[1] - base_release[1], rel_c[0] - base_release[0]) - np.pi / 2
    yaw_route = np.full(n, yaw_grasp)
    yaw_route[mb] = yaw_grasp + ramp(frames[mb], 499, 560) * (yaw_release - yaw_grasp)
    yaw_route[frames >= 560] = yaw_release
    base_route = np.c_[base_xy, yaw_route]
    max_step = float(np.abs(np.diff(base_xy, axis=0)).max())
    if max_step > 0.025 / np.sqrt(2.):
        raise ValueError('base route exceeds the per-frame travel budget: %0.1f mm' % (max_step * 1000))

    np.savez_compressed(package / 'paired_targets.npz', src_frames=frames, video_fps=fps,
                        grip=grip, grip_states=states, T_world_pad=target,
                        T_pad_object=np.linalg.inv(target) @ obj,
                        T_world_gripper=target, T_gripper_object=np.linalg.inv(target) @ obj,
                        T_world_object=obj, T_world_pad_retarget=source_pad, grip_retarget=grip,
                        contact_blend=np.ones(n), base_reference_se2=base_route)

    rack_mesh = trimesh.load(assets / 'table.obj', force='mesh', process=False)
    counter_mesh = trimesh.load(assets / 'chair.obj', force='mesh', process=False)
    supports = dict(table=dict(center=[float(rack_center[0]), float(rack_center[1]), rack_top],
                               half_extents=[float(rack_mesh.extents[0] / 2), float(rack_mesh.extents[1] / 2)], yaw=0.),
                    chair=dict(center=[float(counter_mesh.vertices.mean(0)[0]), float(counter_mesh.vertices.mean(0)[1]), counter_top],
                               half_extents=[float(counter_mesh.extents[0] / 2), float(counter_mesh.extents[1] / 2)], yaw=0.))
    geometry = dict(source_video=args.video.name, grasp_z_m=0.0,
        instruction='Take the flask out of the open oven by the neck and put it upright on the black countertop.',
        supports=supports,
        contact_refinement=dict(grasp_window=[412, 426], stationary_on_table_through_frame=456,
                                target_jaw_gap_max_mm=4.),
        initial_case_bottom_above_table_mm=.5, final_case_bottom_above_chair_mm=.5,
        base_reference_xy_tolerance_m=0.03, base_reference_yaw_tolerance_deg=8.0,
        torso_pitch_limit_deg=[22., 26., 26.],
        mobile_release=dict(scene_asset=str(assets), seat_frame=592,
                            support_name='black countertop', open_clearance_m=0.035),
        full_scene=dict(source_sha256=sha256(args.video),
            ras_final_glb_sha256=audit['assets'].get('final_scene_world.glb'),
            support_nodes=dict(table=['oven_rack'], chair=['black_countertop']),
            dynamic_nodes=['flask_0'], mirror_from_source=True, scale=1.0,
            registration=dict(source=str(audit['registration']['source']), scale=audit['registration']['scale']),
            scene_shift_xy=shift.tolist(),
            grasp_mode='neck', neck_point=neck_pt.tolist(),
            source_windows=dict(door_open=363, hands_enter=[394, 448], extraction=[455, 469],
                                neck_up=[499, 515], release=[584, 586]),
            measured_sag_compensation_m=sag.tolist(),
            release_pose_discrepancy_mm=float((counter_top - 0.747) * 1000),
            files={q.name: sha256(q) for q in assets.iterdir()}))
    (package / 'geometry.json').write_text(json.dumps(geometry, indent=2) + '\n')
    print(json.dumps(dict(frames=n, mocap_exact=exact, pad_yaw_deg=pad_yaw_deg,
                          closed=float(closed), opened=float(opened),
                          neck_point=neck_pt.tolist(), spawn_center=spawn_c.tolist(),
                          release_center=rel_c.tolist(), rel_pad_c=rel_pad_c.tolist(),
                          base_route_max_step_mm=round(max_step * 1000, 2),
                          yaw_grasp_deg=round(float(np.degrees(yaw_grasp)), 1),
                          yaw_release_deg=round(float(np.degrees(yaw_release)), 1)), indent=2), flush=True)


if __name__ == '__main__':
    main()
