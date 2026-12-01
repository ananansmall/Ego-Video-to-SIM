"""Pair the 7.mp4 RAS scene and mirrored EgoFound3R targets for R1."""
import argparse
import json
import pickle
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'456483158-mobile-grasp/scene_agile'))
from build_paired_scene import plane
from finish_456 import arm_info
from prepare_full_scene import sha256, support_height, w2c_to_c2w
from replay_paired_scene import bp, build_scene, lrt, package_sha256, rg


def ramp(frames, start, stop):
    u = np.clip((frames-start)/(stop-start), 0., 1.)
    return u*u*u*(10.+u*(-15.+6.*u))


def pose_sequence(position, orientation):
    out = np.repeat(np.eye(4)[None], len(position), axis=0)
    out[:, :3, 3] = position
    out[:, :3, :3] = orientation
    return out


def measured_table(args, ids, scale, flip):
    """Recover the red support from the same RAS map when SAM3 omits it."""
    calibration = json.loads((args.ras/'coordinate_alignment.json').read_text())
    R = np.asarray(calibration['R'])
    t = np.asarray(calibration['t'])
    with np.load(args.map) as data:
        raw_frames = data['source_frames']
        if not np.array_equal(raw_frames, ids):
            raise ValueError('Red tabletop map and RAS manifest have different source frame IDs')
        points = data['points'][:, ::4, ::4]
        rgb = data['rgb'][:, ::4, ::4]
        if np.issubdtype(rgb.dtype,np.floating):
            rgb = np.uint8(255*np.clip(rgb,0,1))
        confidence = data['confidence'][:, ::4, ::4]
    red, green, blue = np.moveaxis(rgb.astype(float), -1, 0)
    selected = ((red>35.) & (red>1.38*green) & (red>1.20*blue) &
                (confidence>1.05) & np.isfinite(points).all(axis=-1))
    colors = rgb[selected]
    world = scale*((points[selected] @ R.T+t) @ flip)
    if len(world) < 1000:
        raise ValueError('The 7.mp4 RGB-D map has too few red tabletop points')
    h,w = rgb.shape[1:3]
    yy,xx = np.ogrid[:h,:w]
    working_surface = (yy>=.49*h) & (yy<=.79*h) & (xx>=.27*w) & (xx<=.77*w)
    center_pixels = np.broadcast_to(working_surface,selected.shape)[selected]
    sample = world[center_pixels]
    if len(sample) < 300:
        raise ValueError('Too little red depth in the visible pick and plate region')
    origin, normal, fit_error = plane(sample[::max(1,len(sample)//25000)])
    if normal[2] < 0:
        normal = -normal
    residual = (world-origin)@normal
    good = abs(residual)<.023
    if abs(normal[2]) < .70 or fit_error>.027 or np.mean(good)<.14:
        raise ValueError(f'Red tabletop fit: normal={normal}, inliers={np.mean(good):.3f}, point_count={len(world)}, residual_p80_m={np.quantile(abs(residual),.8):.3f}')
    world = world[good]-residual[good,None]*normal
    colors = colors[good]
    lo, hi = np.quantile(world[:,:2],[.008,.992],axis=0)
    good = ((world[:,:2]>=lo)&(world[:,:2]<=hi)).all(axis=1)
    world, colors = world[good], colors[good]
    cells = np.floor(world[:,:2]/.012).astype(int)
    _, indexes = np.unique(cells,axis=0,return_index=True)
    world, colors = world[indexes], colors[indexes]
    tri = Delaunay(world[:,:2]).simplices
    mesh = trimesh.Trimesh(vertices=world,faces=tri,process=False)
    mesh.visual.vertex_colors = colors
    if np.mean(mesh.face_normals[:,2])<0:
        mesh.invert()
    return mesh, dict(map_sha256=sha256(args.map), red_points=int(selected.sum()),
                      plane_normal=normal.tolist(), roi_residual_p80_mm=fit_error*1000,
                      selected_red_inlier_fraction=float(np.mean(abs(residual)<.023)),
                      inlier_count=int(len(indexes)))


def align_plate(parts, tabletop, xy, args, world_from_room):
    """Correct the reconstructed plate's thickness with the observed blue depth."""
    with (args.ras/'_pre_dedup_masks.pkl').open('rb') as stream:
        cache = pickle.load(stream)
    mask_instances = cache['all_masks']['blue plate']
    if len(mask_instances) != 1:
        raise ValueError('Exactly one source plate segmentation is required')
    measured = np.concatenate([cache['world_points'][item['frame_id']][item['mask']][::12]
                               for item in mask_instances[0] if item['frame_id'] < 18])
    measured = measured[np.isfinite(measured).all(axis=1)]
    measured = measured@world_from_room[:3,:3].T+world_from_room[:3,3]
    measured_height = float(np.quantile(measured[:,2],.95)-tabletop)
    if not .002 < measured_height < .020:
        raise ValueError(f'Observed blue plate depth height {measured_height:.3f} m is inconsistent')
    mesh = trimesh.util.concatenate(parts)
    offsets = np.array([(x,y) for x in (-.024,0.,.024) for y in (-.024,0.,.024)])
    heights = np.array([support_height(mesh,xy+offset) for offset in offsets])
    A = np.c_[offsets,np.ones(len(offsets))]
    a,b,z = np.linalg.lstsq(A,heights,rcond=None)[0]
    normal = np.array([-a,-b,1.])
    rotation,_ = Rotation.align_vectors([[0.,0.,1.]], [normal/np.linalg.norm(normal)])
    pivot = np.r_[xy,z]
    rigid = np.eye(4)
    rigid[:3,:3] = rotation.as_matrix()
    rigid[:3,3] = pivot-rotation.apply(pivot)
    flat = mesh.copy().apply_transform(rigid)
    z_lo = flat.bounds[0,2]
    factor = measured_height/flat.extents[2]
    thickness = np.eye(4)
    thickness[2,2] = factor
    thickness[2,3] = tabletop-factor*z_lo
    T = thickness@rigid
    for part in parts:
        part.apply_transform(T)
    result = trimesh.util.concatenate(parts)
    return result, dict(measured_height_mm=1000*measured_height,
                        raw_height_mm=1000*mesh.extents[2], height_scale=float(factor),
                        pitch_correction_deg=float(np.degrees(rotation.magnitude())),
                        observation_count=len(measured), world_adjustment=T.tolist())


def prepare(args):
    manifest = json.loads((args.ras/'source_manifest.json').read_text())
    raw_glb = args.ras/'final_scene.glb'
    if manifest['source_sha256'] != sha256(args.video) or manifest['final_scene_sha256'] != sha256(raw_glb):
        raise ValueError('The RAS scene is not from this source')
    video = cv2.VideoCapture(str(args.video))
    try:
        frames = np.arange(int(video.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = video.get(cv2.CAP_PROP_FPS)
    finally:
        video.release()
    if len(frames) != 113 or not np.isclose(fps, 30.):
        raise ValueError('Expected 7.mp4 with 113 source frames at 30 fps')

    ids = np.asarray(manifest['extrinsic_source_frames'])
    if len(ids) < 8 or len(np.unique(ids)) != len(ids) or np.any((ids<0)|(ids>=len(frames))):
        raise ValueError('RAS camera entries must have distinct, verified source frame indices')
    ext = np.array([np.loadtxt(args.ras/'extrinsics'/f'{i}.txt') for i in range(len(ids))])
    cam_r, cam_c = w2c_to_c2w(ext)
    ef = np.load(args.ef3r/'camera/traj_c2w.npy')[ids]
    flip = np.diag([-1., 1., 1.])
    ef_from_ras = Rotation.from_matrix(ef[:, :3, :3] @ flip @ np.swapaxes(cam_r, 1, 2) @ flip).mean().as_matrix() @ flip
    X = cam_c @ ef_from_ras.T
    Y = ef[:, :3, 3]
    x = X-X.mean(0); y = Y-Y.mean(0)
    scale = np.sum(x*y)/np.sum(x*x)
    shift = (Y-scale*X).mean(0)
    camera_error = np.linalg.norm(scale*X+shift-Y, axis=1)
    angle_error = np.degrees(Rotation.from_matrix(
        np.swapaxes(ef[:, :3, :3], 1, 2) @ ef_from_ras @ cam_r @ flip).magnitude())
    if not .1 < scale < 5 or np.quantile(camera_error,.95) > .040 or np.quantile(angle_error,.95) > 4.:
        raise ValueError(f'Camera registration mismatch: scale={scale}, p95={np.quantile(camera_error,.95)} m, '
                         f'rotation p95={np.quantile(angle_error,.95)} deg')

    gltf_to_ras = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    seed_transform = np.eye(4)
    seed_transform[:3, :3] = scale*flip@gltf_to_ras
    scene = trimesh.load(raw_glb, force='scene', process=False)
    meshes = {}
    for node in scene.graph.nodes_geometry:
        pose, name = scene.graph[node]
        mesh = scene.geometry[name]
        if isinstance(mesh,trimesh.Trimesh):
            meshes[node] = mesh.copy().apply_transform(seed_transform@pose)

    table_nodes = manifest['support_nodes']['table']
    table_evidence = None
    if not table_nodes:
        table_nodes = ['same_source_red_tabletop']
        meshes[table_nodes[0]], table_evidence = measured_table(args, ids, scale, flip)
    plate_nodes = manifest['support_nodes']['plate']
    duck_nodes = manifest['dynamic_nodes']
    if len(duck_nodes) != 1 or not table_nodes or not plate_nodes:
        raise ValueError('Identify the red support, the blue plate and exactly one pink duck')
    table = trimesh.util.concatenate([meshes[n] for n in table_nodes])
    duck = meshes[duck_nodes[0]]
    plate = trimesh.util.concatenate([meshes[n] for n in plate_nodes])
    top = table.face_normals[:, 2] > .72
    if not top.any():
        raise ValueError('Red table mesh has no upward support faces')
    up = np.average(table.face_normals[top], axis=0, weights=table.area_faces[top])
    tilt, _ = Rotation.align_vectors([[0.,0.,1.]], [up/np.linalg.norm(up)])
    eye = tilt.apply(scale*(cam_c[0]@flip))
    target = tilt.apply(duck.bounds.mean(0))
    forward = target[:2]-eye[:2]
    yaw = np.pi/2-np.arctan2(forward[1],forward[0])
    W = (Rotation.from_euler('z',yaw)*tilt).as_matrix()
    sim_world = np.eye(4)
    sim_world[:3, :3] = W
    duck_xy = (W @ duck.bounds.mean(0))[:2]
    sim_world[:2, 3] = [0., .30]-duck_xy
    for mesh in meshes.values():
        mesh.apply_transform(sim_world)
    table = trimesh.util.concatenate([meshes[n] for n in table_nodes])
    duck = meshes[duck_nodes[0]]
    plate = trimesh.util.concatenate([meshes[n] for n in plate_nodes])
    pick_xy = duck.bounds.mean(0)[:2]
    place_xy = plate.bounds.mean(0)[:2]
    raw_pick_z = support_height(table, pick_xy)
    shift_z = .78-raw_pick_z
    for mesh in meshes.values():
        mesh.apply_translation([0.,0.,shift_z])
    sim_world[2, 3] = shift_z
    table = trimesh.util.concatenate([meshes[n] for n in table_nodes])
    duck = meshes[duck_nodes[0]]
    plate = trimesh.util.concatenate([meshes[n] for n in plate_nodes])
    table_z = support_height(table, pick_xy)
    # Keep the original plate geometry and use the measured tabletop height to
    # locate its underside when automatic room grounding put it elsewhere.
    plate_floor = support_height(table, place_xy)
    if table_evidence is not None:
        world_from_room = sim_world.copy()
        world_from_room[:3,:3] = scale*W@flip
        plate, plate_evidence = align_plate([meshes[n] for n in plate_nodes],plate_floor,place_xy,args,world_from_room)
    else:
        plate_shift = plate_floor-plate.bounds[0,2]
        for name in plate_nodes:
            meshes[name].apply_translation([0.,0.,plate_shift])
        plate = trimesh.util.concatenate([meshes[n] for n in plate_nodes])
        plate_evidence = dict(shift_z_mm=plate_shift*1000)
    reference_place_xy=place_xy.copy()
    reference_place_z=support_height(plate,reference_place_xy)
    seat_clearance=None
    if args.clearance_probe is not None:
        evidence=json.loads(args.clearance_probe.read_text())
        xs=[]
        for event in evidence:
            if (event.get('frame_index') == 95
                    and event.get('bodies') == ['right_gripper_finger_link2','chair']):
                xs.extend(point['position'][0] for point in event['points']
                          if 'position' in point and np.linalg.norm(point['impulse']) > 1e-6)
        if not xs:
            raise ValueError('No measured finger-to-plate collision point at the stable seat')
        contact_x=float(np.median(xs))
        clearance_m=.005
        west_edge=float(plate.bounds[0,0])
        required_shift_x=west_edge-clearance_m-contact_x
        shift_x=max(required_shift_x,-.035)
        place_xy=place_xy+np.array([shift_x,0.])
        seat_clearance=dict(contact_link='right_gripper_finger_link2',support='chair',
                            measured_contact_x_m=contact_x,plate_west_edge_x_m=west_edge,
                            requested_clearance_m=clearance_m,required_shift_x_m=float(required_shift_x),
                            source_xy_error_cap_m=.035,place_shift_x_m=float(shift_x))
    place_z = support_height(plate, place_xy)
    if not -.005 <= place_z-table_z <= .055:
        raise ValueError(f'Blue plate top is inconsistent with red table: {place_z-table_z:.3f} m')
    if not .10 <= np.linalg.norm(place_xy-pick_xy) <= .55:
        raise ValueError('Unexpected pink duck to blue plate transfer length')

    out = args.out.resolve()
    assets, package = out/'scene_assets', out/'refined'
    assets.mkdir(parents=True, exist_ok=False)
    package.mkdir()
    visible = trimesh.Scene()
    for name, mesh in meshes.items():
        if name not in duck_nodes:
            visible.add_geometry(mesh, node_name=name)
    visible.export(assets/'final_scene_world.glb')
    table.export(assets/'table.obj', include_texture=False)
    plate.export(assets/'chair.obj', include_texture=False)

    center = duck.bounds.mean(0)
    duck = duck.copy().apply_translation(-center)
    duck.export(package/'case_metric.obj')
    # The existing renderer takes a texture path explicitly, so preserve the
    # actual duck texture under its expected filename.
    material = duck.visual.material
    texture = getattr(material, 'baseColorTexture', None)
    if texture is None:
        texture = getattr(material, 'image', None)
    if texture is None:
        raise ValueError('The pink duck asset has no source texture')
    texture.save(package/'material_0.png')
    if not (package/'material.mtl').exists():
        (package/'material.mtl').write_text('newmtl material_0\nmap_Kd material_0.png\n')
    z_min = duck.vertices[:,2].min()
    pick = np.r_[pick_xy, table_z-z_min+.0005]
    place = np.r_[place_xy, place_z-z_min+.0005]
    reference_place = np.r_[reference_place_xy,reference_place_z-z_min+.0005]

    with np.load(args.ef3r/'ef3r_right_targets.npz') as data:
        ef_axes = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
        ef_to_sim = W @ flip @ ef_from_ras.T
        orient = ef_to_sim @ ef_axes.T
        source_R = orient @ data['rot']
        source_p = data['pos'] @ orient.T - shift @ ef_to_sim.T + sim_world[:3,3]
        source_p += rg.PAD_FWD*source_R[:,:,0]
        source_grip = data['grip']
    source_pad = pose_sequence(source_p,source_R)

    # Preserve the source pad trace as evidence. Fit the contact pose and smooth
    # endpoint corrections to the pink duck and blue plate in the new scene.
    turn = np.deg2rad(args.yaw)
    R = Rotation.from_euler('z',np.pi/2+turn).as_matrix()
    offset = R @ [-.005, 0., args.grasp_z]
    pick_pad, seat_pad = pick+offset, place+offset
    seat_R = R
    if args.held_trace:
        evidence = json.loads((args.held_trace.parent/'verdict.json').read_text())
        if evidence.get('ras_final_glb_sha256') != manifest['final_scene_sha256']:
            raise ValueError('The held pose must be measured in the current scene')
        with np.load(args.held_trace) as trace:
            stable = np.flatnonzero((trace['bilateral'] > 0) & (frames >= 55) & (frames < 80))
            if len(stable) < 8:
                raise ValueError('Need a stable measured bilateral grasp before refining the seat')
            held = np.linalg.inv(trace['actual_pad'][stable]) @ trace['actual_object'][stable]
        held_rotation = Rotation.from_matrix(held[:, :3, :3]).mean().as_matrix()
        held_offset = np.median(held[:, :3, 3], axis=0)
        resting_R = R @ held_rotation
        if args.stable_seat:
            rest, probability = duck.convex_hull.compute_stable_poses(sigma=0.,n_samples=1,threshold=.03)
            desired = rest[:,2,:3]
            score = desired @ resting_R[2]
            if not len(score) or np.max(score) < np.cos(np.deg2rad(25.)):
                raise ValueError('No stable near-upright support pose for this grasp')
            close = score >= max(np.max(score)-.025, np.cos(np.deg2rad(25.)))
            index = np.argmax(np.where(close,probability,0.))
            delta,_ = Rotation.align_vectors([resting_R[2]], [desired[index]])
            resting_R = resting_R @ delta.as_matrix()
            seat_R = resting_R @ held_rotation.T
        desired_z = place_z - np.min(duck.vertices @ resting_R[2]) + .0005
        calibrated = json.loads((args.held_trace.parent.parent/'refined/geometry.json').read_text())
        grip_z_delta = args.grasp_z - calibrated.get('grasp_z_m', .004)
        seat_pad = np.r_[place_xy, desired_z+grip_z_delta] - seat_R@held_offset
    span = np.ptp(duck.vertices @ R[:,1])
    closed = lrt.grasp_width_for_object(span, squeeze=args.squeeze)
    opened = min(.048,max(.034,closed+.011))
    if opened <= closed+.005:
        raise ValueError('Selected duck grasp exceeds jaw travel')

    clearance_start = pick_pad+[0.,-.09,.090]
    entry = source_p[0].copy()
    entry[:2] = pick_pad[:2]+np.clip(entry[:2]-pick_pad[:2],-.18,.18)
    entry[2] = max(entry[2], table_z+args.approach_height)
    before = ramp(frames,0,14)
    p = entry + before[:,None]*(clearance_start-entry)
    p[:,:2] += ramp(frames,14,28)[:,None]*(pick_pad[:2]-clearance_start[:2])
    p[:,2] += ramp(frames,16,38)*(pick_pad[2]-clearance_start[2])
    u = ramp(frames, 43, 80)
    lift = ramp(frames,39,50)*(1-ramp(frames,args.descent_start,90))
    p[38:] = (pick_pad + u[:,None]*(seat_pad-pick_pad) + lift[:,None]*[0.,0.,.103])[38:]
    p += ramp(frames,101,112)[:,None]*[0.,-.092,.074]
    turn_to_seat = Rotation.from_matrix(R.T@seat_R).as_rotvec()
    ori = R @ Rotation.from_rotvec(ramp(frames,70,86)[:,None]*turn_to_seat).as_matrix()
    dR = Rotation.from_matrix(source_R[0].T@R).as_rotvec()
    ori[:16] = source_R[0] @ Rotation.from_rotvec(before[:16,None]*dR).as_matrix()
    p[:,2] += args.descent_clearance*ramp(frames,23,29)*(1-ramp(frames,32,38))
    turn_to_seat = Rotation.from_matrix(R.T@seat_R).as_rotvec()
    ori = R @ Rotation.from_rotvec(ramp(frames,70,86)[:,None]*turn_to_seat).as_matrix()
    grip = opened+(closed-opened)*ramp(frames,32,40)
    grip += (opened-closed)*ramp(frames,99,106)
    grip = np.repeat(grip[:,None],2,axis=1)
    target = pose_sequence(p,ori)
    obj = np.repeat(np.eye(4)[None],len(frames),axis=0)
    obj[:,:3,3] = pick + u[:,None]*(reference_place-pick) + lift[:,None]*[0.,0.,.103]
    states = np.zeros(len(frames),int)
    states[32:40],states[40:50],states[50:80],states[80:93],states[93:] = 1,2,3,4,5
    weights = np.ones(len(frames))
    # The original transformed motion is retained in T_world_pad_retarget.
    pair = np.linalg.inv(target)@obj
    np.savez_compressed(package/'paired_targets.npz',src_frames=frames,video_fps=fps,grip=grip,grip_states=states,
        T_world_pad=target,T_pad_object=pair,T_world_gripper=target,T_gripper_object=pair,T_world_object=obj,
        T_world_pad_retarget=source_pad,grip_retarget=source_grip,contact_blend=weights)

    def support(mesh, xyz):
        return dict(center=xyz.tolist(),half_extents=(mesh.extents[:2]/2).tolist(),yaw=0.)
    supports=dict(table=support(table,np.r_[pick_xy,table_z]),chair=support(plate,np.r_[place_xy,place_z]))
    geometry=dict(source_video=args.video.name,grasp_z_m=args.grasp_z,instruction='Move the pink duck onto the blue plate.',
        supports=supports,contact_refinement=dict(grasp_window=[32,40],stationary_on_table_through_frame=40,
        target_jaw_gap_max_mm=4.),initial_case_bottom_above_table_mm=.5,final_case_bottom_above_chair_mm=.5,
        mobile_release=dict(scene_asset=str(assets),seat_frame=90,support_name='blue plate',
                            open_clearance_m=args.open_clearance),
        seat_clearance=seat_clearance,
        full_scene=dict(source_sha256=manifest['source_sha256'],ras_final_glb_sha256=manifest['final_scene_sha256'],
            support_nodes=dict(table=table_nodes,plate=plate_nodes),dynamic_nodes=duck_nodes,
            measured_table=table_evidence,plate_alignment=plate_evidence,world_from_gltf=(sim_world@seed_transform).tolist(),
            mirror_from_source=True,scale=float(scale),camera_center_p95_mm=float(np.quantile(camera_error,.95)*1000),
            camera_angle_p95_deg=float(np.quantile(angle_error,.95)),files={p.name:sha256(p) for p in assets.iterdir()}))
    (package/'geometry.json').write_text(json.dumps(geometry,indent=2)+'\n')

    sim, robot, _ = build_scene(supports,scene_meshes=assets)
    arm,limits = arm_info(robot)
    front = float(table.bounds[0,1])
    base_pick = np.r_[pick[0]+.13, min(pick[1]-.53,front-.28)]
    base_place = np.r_[place[0]+.13, min(place[1]-.53,front-.28)]
    if np.linalg.norm(base_place-base_pick) < .10:
        base_place[0] += np.copysign(.10,place[0]-pick[0])
    base_xy = base_pick + ramp(frames,45,78)[:,None]*(base_place-base_pick)
    base_xy -= np.array(rg.R1_BASE_P)[:2]
    yaw_ref = ramp(frames,45,78)*np.clip(np.arctan2(-(place[0]-pick[0]),.55),-.40,.40)
    _, joints, pe, oe = lrt.solve_wbc_track(robot,'right',arm,limits,base_xy[:,0],base_xy[:,1],list(zip(p,ori)),p,
        bp.se2_pose,bp._gripper_pad_fk,w_pos=55.,w_ori=5.,w_base=8.,w_yaw=8.,w_posture=.2,w_limit=.5,
        w_cont=1.,n_local=1,n_rand=0,max_nfev=75,ref_yaw=yaw_ref,base_range=.0004,yaw_max=.0004,
        base_step_max=.029,joint_step_max=5.5,torso_pitch=np.deg2rad([9.,11.,13.]))
    (out/'refined_ik').mkdir()
    np.savez_compressed(out/'refined_ik/ik_plan.npz',source_frames=frames,package_sha256=package_sha256(package),
        base_se2=np.c_[base_xy,yaw_ref],arm_joint_indices=arm,arm_joint_targets=joints,
        position_error_mm=pe,orientation_error_deg=oe)
    print(json.dumps(dict(pick=pick.tolist(),place=place.tolist(),reference_place=reference_place.tolist(),seat_clearance=seat_clearance,duck_extent=duck.extents.tolist(),
        width=float(span),closed=closed,base_travel=float(np.linalg.norm(base_place-base_pick)),
        ik_p95_mm=float(np.quantile(pe,.95))),indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('ras','video','ef3r','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--map',type=Path,default=Path(__file__).resolve().parent/'ras_map/ras_raw.npz')
    parser.add_argument('--yaw',type=float,default=0.)
    parser.add_argument('--grasp-z',type=float,default=.004)
    parser.add_argument('--approach-height',type=float,default=.160)
    parser.add_argument('--descent-clearance',type=float,default=.023)
    parser.add_argument('--descent-start',type=int,default=76)
    parser.add_argument('--squeeze',type=float,default=.004)
    parser.add_argument('--open-clearance',type=float,default=.018)
    parser.add_argument('--stable-seat',action='store_true')
    parser.add_argument('--clearance-probe',type=Path)
    parser.add_argument('--held-trace',type=Path)
    prepare(parser.parse_args())
