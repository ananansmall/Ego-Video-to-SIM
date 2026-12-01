"""Refine R1 contact targets locally using the aligned AGILE pair and its mesh."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import trimesh

from replay_paired_scene import lrt, package_sha256, rg

FINGER_HALF = np.array([.030, .005, .020])


def ramp(frames, start, stop):
    if start == stop:
        return (frames >= stop).astype(float)
    u = np.clip((frames-start)/(stop-start), 0., 1.)
    return u**3 * (10. + u*(-15. + 6.*u))


def blend_rotations(start, goal, weight):
    delta = Rotation.from_matrix(start.transpose(0, 2, 1) @ goal).as_rotvec()
    return start @ Rotation.from_rotvec(weight[:, None]*delta).as_matrix()


def fit_pinch(mesh, fingers, approach_axis, minimum_height=None):
    """Fit one opposed contact pair on the mesh near the observed grasp."""
    opening = fingers[1]-fingers[0]
    axis = int(np.argmax(np.abs(opening)))
    if axis == approach_axis or np.linalg.norm(opening) < 1e-6:
        raise ValueError('Seed fingers do not define a pinch across the supported object')
    direction = np.eye(3)[axis] * np.sign(opening[axis])
    normals = mesh.face_normals
    facing = normals @ direction
    # Prefer genuine opposed faces, using the measured fingertip pair to
    # rank parallel contact lines on the interior of the box cross section.
    transverse = [i for i in range(3) if i != axis]
    low, high = mesh.bounds
    center = fingers.mean(0)
    grids = [np.r_[np.clip(center[i], low[i]+.2*(high[i]-low[i]), high[i]-.2*(high[i]-low[i])),
                    np.linspace(low[i]+.2*(high[i]-low[i]), high[i]-.2*(high[i]-low[i]), 5)]
             for i in transverse]
    hit = np.flatnonzero(np.abs(facing) > 1e-8)
    triangles = mesh.triangles[hit]
    best = None
    for a in grids[0]:
        for b in grids[1]:
            origin = mesh.centroid.copy()
            origin[transverse] = [a, b]
            t = np.einsum('ij,ij->i', triangles[:, 0]-origin, normals[hit])/facing[hit]
            xyz = origin + t[:, None]*direction
            bary = trimesh.triangles.points_to_barycentric(triangles, xyz)
            valid = np.flatnonzero(np.isfinite(bary).all(1) & (bary >= -1e-7).all(1))
            if len(valid) < 2:
                continue
            ends = valid[[np.argmin(t[valid]), np.argmax(t[valid])]]
            if facing[hit[ends[0]]] > -.75 or facing[hit[ends[1]]] < .75:
                continue
            contacts = xyz[ends]
            if minimum_height is not None:
                up, floor = minimum_height
                if contacts.mean(0) @ up < floor:
                    continue
            cost = np.linalg.norm(contacts-fingers, axis=1).sum()
            if best is None or cost < best[0]:
                best = cost, contacts
    if best is None:
        raise ValueError('No opposing mesh contacts near the grasp seed')
    return best[1], direction


def support_pose(vertices, pose, up_local, support, clearance=0.):
    """Align the resting face and place the whole footprint over its support."""
    correction, _ = Rotation.align_vectors([[0., 0., 1.]], [pose[:3, :3] @ up_local])
    rotation = correction.as_matrix() @ pose[:3, :3]
    center = pose[:3, 3].copy()
    center[2] = support['center'][2] + clearance - np.min(vertices @ rotation[2])
    footprint = (vertices @ rotation.T + center)[:, :2] - support['center'][:2]
    footprint = footprint @ Rotation.from_euler('z', support['yaw']).as_matrix()[:2, :2]
    if np.any(np.abs(footprint) > support['half_extents']):
        raise ValueError('Resting object footprint extends beyond its reconstructed support')
    return rotation, center


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--grasp', type=int, nargs=2, required=True, metavar=('BLEND_START','CONTACT'))
    parser.add_argument('--contact-anchor', type=int, help='AGILE observation used for object-local contact geometry')
    parser.add_argument('--lift-start', type=int, help='Last source frame with a supported table reference')
    parser.add_argument('--seat', type=int, nargs=3, required=True, metavar=('BLEND_START','ON_SUPPORT','ANCHOR'))
    parser.add_argument('--release', type=int, nargs=2, required=True, metavar=('OPEN','WITHDRAWN'))
    parser.add_argument('--support-clearance-mm', type=float, default=2.)
    parser.add_argument('--spawn-clearance-mm', type=float, default=.5)
    parser.add_argument('--pinch-preload-mm', type=float, default=4., help='Reduction of the closed inside jaw gap')
    parser.add_argument('--carry-angular-step-deg', type=float, default=4., help='Maximum per-frame rotation of the carried pad')
    args = parser.parse_args()
    source, out = args.package, args.output
    digest = package_sha256(source)
    with np.load(source/'paired_targets.npz') as data:
        targets = {k:data[k] for k in data.files}
    frames = targets['src_frames']
    approach, grasp = args.grasp
    lower, seat, seat_anchor = args.seat
    release, withdrawn = args.release
    contact_anchor = grasp if args.contact_anchor is None else args.contact_anchor
    lift_start = grasp if args.lift_start is None else args.lift_start
    if not (frames[0] <= approach < grasp <= lift_start < lower < seat <= seat_anchor < release < withdrawn <= frames[-1]
            and frames[0] <= contact_anchor <= frames[-1]):
        parser.error('Expected ordered grasp, seating and release windows inside the source clip')
    if not np.isfinite(args.support_clearance_mm) or args.support_clearance_mm < 0:
        parser.error('Support clearance must be finite and nonnegative')
    if not np.isfinite(args.spawn_clearance_mm) or args.spawn_clearance_mm < 0:
        parser.error('Spawn clearance must be finite and nonnegative')
    if not np.isfinite(args.pinch_preload_mm) or args.pinch_preload_mm < 0:
        parser.error('Pinch preload must be finite and nonnegative')
    if not np.isfinite(args.carry_angular_step_deg) or args.carry_angular_step_deg <= 0:
        parser.error('Carry angular step must be positive and finite')
    meta = json.loads((source/'geometry.json').read_text())
    mesh = trimesh.load(source/'case_metric.obj', force='mesh', process=False)
    i = int(np.searchsorted(frames, grasp))
    anchor_i = int(np.searchsorted(frames, contact_anchor))
    lift_i = int(np.searchsorted(frames, lift_start))
    j = int(np.searchsorted(frames, seat_anchor))
    original_object = targets['T_world_object']
    obj = original_object.copy()
    up_axis = int(np.argmax(np.abs(obj[0, 2, :3])))
    up_local = np.eye(3)[up_axis]*np.sign(obj[0, 2, up_axis])
    table = meta['supports']['table']
    original_spawn_gap = obj[0, 2, 3] + np.min(mesh.vertices @ obj[0, 2, :3]) - table['center'][2]
    initial_R, initial_p = support_pose(mesh.vertices, obj[0], up_local, table,
                                        args.spawn_clearance_mm/1000.)
    anchor_fingers = targets['object_local_joints'][anchor_i, [4, 8]]
    _, y = fit_pinch(mesh, anchor_fingers, up_axis)
    # Keep the SVD retarget's approach direction as close as the selected
    # opposing surfaces and the physical R1 pads allow.
    original_pad = targets['T_world_gripper'].copy()
    original_pad[:, :3, 3] += rg.PAD_FWD * original_pad[:, :3, 0]
    source_x = initial_R.T @ original_pad[i, :3, 0]
    x = source_x - (source_x @ y)*y
    if np.linalg.norm(x) < 1e-8:
        x = -up_local
    x /= np.linalg.norm(x)
    if y @ (initial_R.T @ original_pad[i, :3, 1]) < 0:
        y = -y
    clearance = args.support_clearance_mm/1000.
    grasp_local_R = np.stack([x, y, np.cross(x, y)], axis=1)
    projection = np.abs(up_local @ grasp_local_R)
    minimum_center_height = projection @ FINGER_HALF + clearance
    # Search an opposed patch higher on the same faces before changing the
    # retargeted orientation. Keep a 1 mm margin inside the collision pads.
    max_raise = np.min((FINGER_HALF-.001)/np.maximum(projection, 1e-12))
    bottom_local = np.min(mesh.vertices@up_local)
    contacts, _ = fit_pinch(mesh, anchor_fingers, up_axis,
                            minimum_height=(up_local, bottom_local+minimum_center_height-max_raise))
    width = float(np.linalg.norm(contacts[1]-contacts[0]))
    q_close = lrt.grasp_width_for_object(width, squeeze=args.pinch_preload_mm/1000.)
    if not 0 < q_close < lrt.GRIP_MAX:
        raise ValueError('Contact chord is outside the calibrated R1 jaw range')
    contact_mid = contacts.mean(0)
    contact_raise = max(0., minimum_center_height-(contact_mid@up_local-bottom_local))
    contact_delta = contact_raise * up_local
    if np.any(np.abs(contact_delta @ grasp_local_R) >= FINGER_HALF):
        raise ValueError('Retargeted approach leaves no contact patch inside the R1 fingers')
    grasp_local_p = contact_mid + contact_delta
    support = meta['supports']['chair']
    seated_R, seated_p = support_pose(mesh.vertices, original_object[j], up_local, support)
    # Use the SVD retarget as the carry motion and AGILE only for the fixed
    # grasp relationship. Anchor the trajectory at physical table and chair
    # poses while retaining intermediate retarget displacements and rotations.
    carried = (frames >= lift_start) & (frames <= seat)
    last_carry = int(np.searchsorted(frames, seat))
    carry_weight = ramp(frames[carried], lift_start, seat)
    correction_R = Rotation.from_matrix(np.stack((initial_R@grasp_local_R@original_pad[lift_i, :3, :3].T,
                                                  seated_R@grasp_local_R@original_pad[last_carry, :3, :3].T)))
    carried_pad_R = Slerp([0., 1.], correction_R)(carry_weight).as_matrix() @ original_pad[carried, :3, :3]
    carried_pad_p = (original_pad[carried, :3, 3]
        +(1.-carry_weight[:, None])*(initial_p+initial_R@grasp_local_p-original_pad[lift_i, :3, 3])
        +carry_weight[:, None]*(seated_p+seated_R@grasp_local_p-original_pad[last_carry, :3, 3]))
    raw_steps = Rotation.from_matrix(np.swapaxes(carried_pad_R[:-1],1,2)@carried_pad_R[1:]).magnitude()
    # The source SVD can flip a held wrist over one frame. Use the existing
    # pose cleaner on the carry interval, then bound its geodesic rotation.
    clean_p,clean_R,bad_frames=lrt.clean_pose_sequence(carried_pad_p,carried_pad_R,smooth_win=7)
    clean_p += ((1.-carry_weight[:, None])*(carried_pad_p[0]-clean_p[0])
                +carry_weight[:, None]*(carried_pad_p[-1]-clean_p[-1]))
    carried_pad_p=clean_p
    clean_R[0]=initial_R@grasp_local_R
    clean_R[-1]=seated_R@grasp_local_R
    step_limit=np.deg2rad(args.carry_angular_step_deg)
    for k in range(1,len(clean_R)):
        delta=Rotation.from_matrix(clean_R[k-1].T@clean_R[k]).as_rotvec()
        length=np.linalg.norm(delta)
        if length>step_limit:
            clean_R[k]=clean_R[k-1]@Rotation.from_rotvec(delta*(step_limit/length)).as_matrix()
    carried_pad_R=clean_R
    obj[carried, :3, :3] = carried_pad_R @ grasp_local_R.T
    obj[carried, :3, 3] = carried_pad_p-obj[carried, :3, :3]@grasp_local_p
    obj[frames < lift_start, :3, :3], obj[frames < lift_start, :3, 3] = initial_R, initial_p
    # Clear the table with the box before following any lateral component of
    # the retarget. Fade back into the carried retarget during the observed lift.
    lift_end = min(lower, lift_start+12)
    lift_frames = (frames >= lift_start) & (frames < lift_end)
    clear_height = np.ptp(mesh.vertices@up_local) + clearance
    lifted_p = initial_p + ramp(frames[lift_frames], lift_start, min(lift_end,lift_start+6))[:, None]*[0.,0.,clear_height]
    lift_blend = ramp(frames[lift_frames], lift_start+min(4,(lift_end-lift_start)//2), lift_end)
    obj[lift_frames, :3, 3] = (1.-lift_blend[:, None])*lifted_p + lift_blend[:, None]*obj[lift_frames, :3, 3]
    obj[lift_frames, :3, :3] = blend_rotations(np.broadcast_to(initial_R, (lift_frames.sum(),3,3)),
                                                obj[lift_frames, :3, :3], lift_blend)
    # Keep the carried case and fingers above the table until their projected
    # footprint clears its edge. Correct only height where clearance requires it.
    table_axes = Rotation.from_euler('z', table['yaw']).as_matrix()[:2, :2]
    object_vertices = mesh.vertices @ np.swapaxes(obj[:, :3, :3], 1, 2) + obj[:, None, :3, 3]
    table_xy = (object_vertices[:, :, :2]-table['center'][:2]) @ table_axes
    table_extent = np.asarray(table['half_extents']) + FINGER_HALF[0]
    overlaps = ((table_xy.min(1)<=table_extent)&(table_xy.max(1)>=-table_extent)).all(1)
    carried_pad_R = obj[:, :3, :3] @ grasp_local_R
    carried_pad_p = obj[:, :3, 3] + obj[:, :3, :3]@grasp_local_p
    lowest = np.minimum(object_vertices[:, :, 2].min(1),
                        carried_pad_p[:, 2] - np.abs(carried_pad_R[:, 2, :])@FINGER_HALF)
    need_clearance = overlaps & (frames > lift_start) & (frames < lower)
    lift_correction = np.where(need_clearance, np.maximum(0.,table['center'][2]+clear_height-lowest),0.)
    # Spread the correction across nearby frames to keep the table-edge join smooth.
    spread = lift_correction.copy()
    for offset in range(1,5):
        fraction = (5-offset)/5
        spread[offset:] = np.maximum(spread[offset:],fraction*lift_correction[:-offset])
        spread[:-offset] = np.maximum(spread[:-offset],fraction*lift_correction[offset:])
    spread *= ramp(frames, lift_start, min(lift_end,lift_start+6))
    obj[:, 2, 3] += spread
    seat_weight = ramp(frames, lower, seat)
    obj[:, :3, :3] = blend_rotations(obj[:, :3, :3], seated_R, seat_weight)
    obj[:, :3, 3] = (1.-seat_weight[:, None])*obj[:, :3, 3] + seat_weight[:, None]*seated_p

    pad = original_pad.copy()
    fully_open = min(release+4, withdrawn-1)
    align = max(approach+1,grasp-4)
    closed = min(lift_start,grasp+4)
    weight = ramp(frames, approach, align)*(1.-ramp(frames, fully_open, withdrawn))
    desired_R = obj[:, :3, :3] @ grasp_local_R
    desired_p = np.einsum('fij,j->fi', obj[:, :3, :3], grasp_local_p) + obj[:, :3, 3]
    pad[:, :3, :3] = blend_rotations(pad[:, :3, :3], desired_R, weight)
    pad[:, :3, 3] = (1.-weight[:, None])*pad[:, :3, 3] + weight[:, None]*desired_p
    unchanged = weight == 0
    pad[unchanged] = original_pad[unchanged]
    original_grip = targets['grip'].copy()
    # Keep the jaws clear of the case while aligning the wrist. Close only
    # after reaching the local target, and reopen before withdrawing.
    q_open = min(lrt.GRIP_MAX, (width + 2*FINGER_HALF[1] - lrt.GRIP_INNER_A)/lrt.GRIP_INNER_K)
    closed_weight = ramp(frames, align, closed)*(1.-ramp(frames, release, fully_open))
    local_grip = q_open+(q_close-q_open)*closed_weight
    grip = original_grip*(1.-weight[:, None]) + weight[:, None]*local_grip[:, None]
    approach_frames = (frames > approach) & (frames < align)
    finger_drop = np.abs(pad[:, 2, :3]) @ FINGER_HALF
    safe_z = table['center'][2] + clearance + finger_drop
    pad[approach_frames, 2, 3] = np.maximum(pad[approach_frames, 2, 3], safe_z[approach_frames])
    # Preserve the raw MANO observations for diagnosis, including their separation from the box.
    targets.update(T_world_pad=pad, T_pad_object=np.linalg.inv(pad)@obj,
                   T_world_object=obj, T_gripper_object=np.linalg.inv(targets['T_world_gripper'])@obj,
                   grip=grip,T_world_pad_retarget=original_pad,grip_retarget=original_grip,
                   contact_blend=weight)
    if not np.array_equal(grip[unchanged], original_grip[unchanged]):
        raise ValueError('A free-motion frame changed its source retargeted jaw width')
    targets['object_local_joints'] = np.einsum(
        'fij,fki->fkj', obj[:, :3, :3], targets['world_joints']-obj[:, None, :3, 3])
    if not np.allclose(pad@targets['T_pad_object'], obj, atol=1e-9):
        raise ValueError('Refined pad and object transforms do not compose')
    # Measure planned jaw surfaces independently of the unchanged MANO tips.
    jaw_gap = lrt.GRIP_INNER_A + lrt.GRIP_INNER_K*grip[:, 0]
    pad_local = targets['T_pad_object']
    local_pad = np.linalg.inv(pad_local)
    jaw_offset = .5*jaw_gap[:, None]*local_pad[:, :3, 1]
    jaw = local_pad[:, :3, 3] - np.einsum('fij,j->fi', local_pad[:, :3, :3], grasp_local_R.T @ contact_delta)
    near = (frames >= approach) & (frames <= withdrawn)
    query = np.stack([jaw-jaw_offset, jaw+jaw_offset], axis=1)
    distances = np.full((len(frames), 2), np.nan)
    points = query[near].reshape(-1, 3)
    distances[near] = np.concatenate([
        trimesh.proximity.closest_point_naive(mesh, points[k:k+8])[1]
        for k in range(0, len(points), 8)
    ]).reshape(-1, 2)
    full = (frames >= closed) & (frames <= release)
    bottom = np.min(mesh.vertices @ obj[:, 2, :3].T, axis=0)+obj[:, 2, 3]
    spawn_gap = float(bottom[0]-table['center'][2])
    if not np.isclose(spawn_gap, args.spawn_clearance_mm/1000., atol=1e-9):
        raise ValueError('Initial mesh bottom does not match the table clearance')
    seat_frames = (frames >= seat) & (frames <= release)
    finger_bottom = pad[:, 2, 3] - np.abs(pad[:, 2, :3]) @ FINGER_HALF
    measured_clearance = float(np.min(finger_bottom[seat_frames])-support['center'][2])
    if measured_clearance+1e-8 < clearance:
        raise ValueError('Seated finger collision box penetrates the chair clearance')
    report = dict(input_package_sha256=digest, grasp_window=args.grasp, seat_window=args.seat,
                  release_window=args.release, mesh_contact_points_m=contacts.tolist(),
                  contact_width_mm=1000*width, contact_frames=int(full.sum()),
                  wrist_aligned_source_frame=int(align),jaw_closed_source_frame=int(closed),
                  pinch_preload_mm=args.pinch_preload_mm,
                  contact_patch_raise_mm=1000*contact_raise,
                  seated_finger_clearance_mm=1000*measured_clearance,
                  initial_table_gap_before_mm=1000*original_spawn_gap,
                  initial_table_gap_after_mm=1000*spawn_gap,
                  object_local_contact_observation_frame=int(contact_anchor),
                  carry_motion_source='SVD retargeted pad with calibrated contact endpoints',
                  carry_raw_max_step_deg=float(np.degrees(raw_steps.max())),
                  carry_angular_step_limit_deg=args.carry_angular_step_deg,
                  carry_retarget_outlier_source_frames=frames[carried][bad_frames].tolist(),
                  stationary_on_table_through_frame=int(lift_start),
                  local_lift_blend_end_frame=int(lift_end),
                  carry_table_clearance_correction_max_mm=1000*float(spread.max()),
                  observed_object_at_grasp_correction_mm=1000*float(np.linalg.norm(initial_p-original_object[i, :3, 3])),
                  preserved_retarget_frames=int(unchanged.sum()),
                  preserved_retarget_pregrasp_frames=int((frames<=approach).sum()),
                  target_jaw_gap_max_mm=float(distances[full].max()*1000),
                  target_jaw_gap_p95_mm=float(np.quantile(distances[full].max(1), .95)*1000),
                  maximum_pad_shift_mm=float(np.linalg.norm(pad[:, :3, 3]-original_pad[:, :3, 3], axis=1).max()*1000),
                  seated_bottom_error_mm=float(1000*(bottom[np.searchsorted(frames, seat)]-support['center'][2])),
                  geometry_only=True)
    out.mkdir(parents=True, exist_ok=False)
    for name in ('case_metric.obj', 'material.mtl', 'material_0.png'):
        shutil.copyfile(source/name, out/name)
    shutil.copyfile(source/'pair_evidence.csv', out/'input_pair_evidence.csv')
    meta['contact_refinement'] = report
    meta['initial_case_bottom_above_table_mm'] = 1000*spawn_gap
    meta['final_case_bottom_above_chair_mm'] = float(1000*(bottom[-1]-support['center'][2]))
    (out/'geometry.json').write_text(json.dumps(meta, indent=2)+'\n')
    (out/'contact_refinement.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(out/'paired_targets.npz', **targets)
    correction_deg = np.degrees(Rotation.from_matrix(np.swapaxes(original_pad[:, :3, :3],1,2)@pad[:, :3, :3]).magnitude())
    np.savetxt(out/'contact_windows.csv',
               np.c_[frames, weight, distances*1000, bottom*1000, grip[:, 0]*1000,
                     np.linalg.norm(pad[:, :3, 3]-original_pad[:, :3, 3], axis=1)*1000,correction_deg],
               delimiter=',', fmt=['%d','%.6f']+['%.4f']*6,
               header=('source_frame,contact_blend,pad_1_to_mesh_mm,pad_2_to_mesh_mm,case_bottom_world_z_mm,'
                       'joint_command_mm,retarget_position_correction_mm,retarget_rotation_correction_deg'),
               comments='')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
