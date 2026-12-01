"""Join one RAS reconstruction and one AGILE run on the original video clock."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/compat'))
sys.path.insert(0, '/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts/legacy_examples/agile')
sys.path.insert(0, str(ROOT / 'examples/egoexplore/video_to_r1'))
from agile_to_targets import svd_gripper_pose
from pair_construction import dense_hand_world

# Source-frame polygons in normalized RGB coordinates. Samples are on the
# unoccluded surfaces, outside the hand and the movable case.
SURFACE_ROIS = {
    'table': [(0, .08, .78, .23, .40), (60, .10, .78, .12, .40)],
    'chair': [(220, .33, .58, .43, .82), (299, .22, .34, .74, .94),
              (299, .24, .55, .69, .78)],
    'floor': [(195, .21, .46, .29, .34), (299, .10, .22, .59, .66)],
}
# Polygon footprints visible in the source. Projection onto the fitted planes
# gives support bounds without importing a second scene.
SUPPORT_POLYGONS = {
    'table': (0, [(0, .12), (.96, .20), (.80, .99), (0, .88)]),
    'chair': (299, [(.20, .73), (.39, .61), (.79, .59), (.96, .73),
                    (.96, .99), (.22, .99)]),
}


def plane(points):
    selected = points
    for _ in range(4):
        origin = selected.mean(0)
        normal = np.linalg.svd(selected - origin, full_matrices=False)[2][-1]
        err = np.abs((points - origin) @ normal)
        selected = points[err <= np.quantile(err, .8)]
    return origin, normal, float(np.quantile(err, .8))


def interp(frames, values, timeline):
    flat = values.reshape(len(frames), -1)
    return np.stack([np.interp(timeline, frames, col) for col in flat.T], 1).reshape(
        len(timeline), *values.shape[1:])


def rotation_interp(frames, values, timeline):
    return Slerp(frames, Rotation.from_matrix(values))(timeline).as_matrix()


def rigid(rot, pos):
    result = np.repeat(np.eye(4)[None], len(pos), axis=0)
    result[:, :3, :3], result[:, :3, 3] = rot, pos
    return result


def mask_at(mask_dir, source_frame, width, height):
    masks = []
    for name in ('hand', 'object'):
        path = mask_dir / name / f'{source_frame // 3:05d}.png'
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
        if mask is None:
            raise ValueError(f'Missing dynamic mask: {path}')
        masks.append(cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0)
    return cv2.dilate((masks[0] | masks[1]).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0


def calibrate_scene(ras, raw, good, cam_R, cam_C, table_height, out):
    map_frames = ras['source_frames']
    _, height, width, _ = raw.shape

    surfaces = {}
    for name, rois in SURFACE_ROIS.items():
        stats = []
        for f, x0, x1, y0, y1 in rois:
            pts = raw[np.searchsorted(map_frames, f), int(y0*height):int(y1*height):3,
                      int(x0*width):int(x1*width):3].reshape(-1, 3)
            stats.append(plane(pts[np.isfinite(pts).all(1)]))
        surfaces[name] = stats
    t0 = np.mean([p for p, _, _ in surfaces['table']], axis=0)
    c0 = np.mean([p for p, _, _ in surfaces['chair']], axis=0)
    f0 = np.mean([p for p, _, _ in surfaces['floor']], axis=0)
    normals = [n * np.sign(n @ (t0-f0)) for _, n, _ in surfaces['table']]
    up = np.mean(normals, axis=0)
    up /= np.linalg.norm(up)
    forward = c0-t0
    forward -= (forward @ up)*up
    forward /= np.linalg.norm(forward)
    world_R = np.stack([np.cross(forward, up), forward, up])
    scene_scale = table_height / ((t0-f0) @ up)
    offset = -scene_scale * (world_R @ t0)
    offset[2] = -scene_scale * (world_R @ f0)[2]

    def world(points):
        return scene_scale * (points @ world_R.T) + offset

    def support_geometry(name, point_on_plane):
        source, xy = SUPPORT_POLYGONS[name]
        k = np.searchsorted(map_frames, source)
        image_points = np.c_[np.asarray(xy)*[width, height], np.ones(len(xy))]
        rays = (image_points @ np.linalg.inv(ras['K_mean']).T) @ cam_R[k].T
        depth_at_plane = ((point_on_plane-cam_C[k]) @ up) / (rays @ up)
        poly = world(cam_C[k] + depth_at_plane[:, None]*rays)
        min_rect = cv2.minAreaRect(poly[:, :2].astype(np.float32))
        corners = cv2.boxPoints(min_rect).astype(float)
        edges = np.roll(corners, -1, axis=0) - corners
        spans = np.linalg.norm(edges, axis=1)
        # Give the side of greater length the local x axis for deterministic export.
        i = int(np.argmax(spans))
        z = float(world(point_on_plane)[2])
        return dict(center=[*corners.mean(0).tolist(), z],
                    half_extents=(spans[[i, (i+1)%4]]/2).tolist(),
                    yaw=float(np.arctan2(edges[i, 1], edges[i, 0])))

    supports = {'table': support_geometry('table', t0),
                'chair': support_geometry('chair', c0)}
    if not 0 < supports['chair']['center'][2] < supports['table']['center'][2]:
        raise ValueError(f'Invalid gravity/support ordering: {supports}')
    points = world(raw[:, ::3, ::3][good[:, ::3, ::3]])
    rgb = ras['rgb'][:, ::3, ::3][good[:, ::3, ::3]]
    _, selected = np.unique(np.floor(points/.01).astype(np.int32), axis=0, return_index=True)
    rgb = rgb[selected]
    if rgb.max() > 1.5:
        rgb = rgb/255.
    points = points[selected].astype(np.float32)
    rgb = rgb.clip(0, 1).astype(np.float32)
    trimesh.PointCloud(points, colors=np.rint(255*rgb).astype(np.uint8)).export(out/'scene_static.ply')
    np.savez_compressed(out/'scene_static.npz', points=points, colors=rgb,
                        mocap_world=np.array([1], dtype=np.uint8))
    environment = trimesh.Scene()
    for name, support in supports.items():
        box = trimesh.creation.box([*np.asarray(support['half_extents'])*2, .045])
        matrix = trimesh.transformations.rotation_matrix(support['yaw'], [0, 0, 1])
        matrix[:3, 3] = np.asarray(support['center']) - [0, 0, .0225]
        box.apply_transform(matrix)
        box.visual.face_colors = [210, 211, 209, 255] if name == 'table' else [79, 81, 83, 255]
        environment.add_geometry(box, geom_name=name, node_name=name)
    environment.export(out/'scene_supports.glb')
    return {
        'ras_map_frames': map_frames.tolist(), 'static_point_count': len(points),
        'scene_scale': scene_scale, 'scene_rotation': world_R.tolist(),
        'scene_translation': offset.tolist(), 'table_height_anchor_m': table_height,
        'supports': supports,
        'surface_evidence': {name: [
            {'source_frame': roi[0], 'normal_angle_deg': float(np.degrees(np.arccos(np.clip(abs(n @ up), 0., 1.)))),
             'residual_p80_mm': 1000*e*scene_scale} for roi, (_, n, e) in zip(SURFACE_ROIS[name], records)]
            for name, records in surfaces.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--aligned', type=Path)
    parser.add_argument('--mask-dir', type=Path, required=True)
    parser.add_argument('--phase-labels', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--table-height', type=float, default=.78)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--scene-only', action='store_true')
    mode.add_argument('--scene-dir', type=Path)
    args = parser.parse_args()
    if not args.scene_only and (args.aligned is None or args.phase_labels is None):
        parser.error('--aligned and --phase-labels are required when exporting a pair')
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ras = np.load(args.map)
    map_frames, w2c = ras['source_frames'], ras['w2c']
    raw, conf, depth = (ras[key] for key in ('points', 'confidence', 'depth'))
    _, height, width, _ = raw.shape
    cam_R = w2c[:, :3, :3].transpose(0, 2, 1)
    cam_C = -np.einsum('fij,fj->fi', cam_R, w2c[:, :3, 3])
    masks = [mask_at(args.mask_dir, int(f), width, height) for f in map_frames]
    good = np.isfinite(raw).all(-1) & np.isfinite(conf) & (conf > 1.5) & ~np.stack(masks)
    digest = hashlib.sha256()
    with args.map.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if args.scene_dir is None:
        scene = calibrate_scene(ras, raw, good, cam_R, cam_C, args.table_height, out)
        scene['map_sha256'] = digest.hexdigest()
        (out/'calibration.json').write_text(json.dumps(scene, indent=2)+'\n')
    else:
        scene = json.loads((args.scene_dir/'calibration.json').read_text())
        if scene['map_sha256'] != digest.hexdigest():
            raise ValueError('Scene calibration belongs to a different RAS map. Run the scene stage again.')
    if args.scene_only:
        print(json.dumps(scene, indent=2), flush=True)
        return

    scene_scale = scene['scene_scale']
    world_R = np.asarray(scene['scene_rotation'])
    offset = np.asarray(scene['scene_translation'])
    supports = scene['supports']

    aligned = args.aligned
    meta = json.loads((aligned/'export_metadata.json').read_text())
    if meta['coordinates'] != 'opencv-camera-metres':
        raise ValueError(f'Unexpected AGILE camera convention: {meta["coordinates"]}')
    cameras = np.load(aligned/'camera_data.npz')
    source_frames = np.asarray(cameras['prediction_frame_ids'], dtype=int)*3
    mi = np.searchsorted(map_frames, source_frames)
    if (mi >= len(map_frames)).any() or not np.array_equal(map_frames[mi], source_frames):
        raise ValueError('AGILE anchors must also be RAS mapping input frames')
    if len(source_frames) < 2 or np.any(np.diff(source_frames) <= 0):
        raise ValueError('AGILE anchors must be ordered and unique')

    agile_depth = cameras['rgbd'][..., 3]
    ratios = []
    for i, j in enumerate(mi):
        d = cv2.resize(agile_depth[i], (width, height), interpolation=cv2.INTER_NEAREST)
        valid = good[j] & np.isfinite(d) & (d > 0) & (depth[j] > 0)
        ratio = scene_scale * depth[j][valid][::30] / d[valid][::30]
        if len(ratio) < 10:
            raise ValueError(f'Insufficient common static depth at F{source_frames[i]}')
        ratios.append(float(np.median(ratio)))
    # A single similarity scale applies to both entities, with the static
    # pixels providing calibration evidence and dynamic pixels held out.
    pair_scale = float(np.median(ratios))
    poses = np.load(aligned/'object_poses.npz')
    T_co = poses['object_poses_in_cam'].astype(float)
    joints = np.load(aligned/'optimized_mano_joints.npz')['mano_joints'][:, 0].astype(float)
    obj_R = T_co[:, :3, :3]
    obj_p = T_co[:, :3, 3]
    if (not np.isfinite(joints).all() or not np.isfinite(T_co).all()
            or not np.allclose(obj_R @ obj_R.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(obj_R), 1, atol=1e-4)):
        raise ValueError('Invalid AGILE joints or rigid poses')
    object_local_joints = pair_scale * np.einsum('fij,fki->fkj', obj_R, joints-obj_p[:, None])
    R_wc = world_R @ cam_R
    C_wc = scene_scale * (cam_C @ world_R.T) + offset
    object_anchor_R = R_wc[mi] @ obj_R
    object_anchor_p = C_wc[mi] + pair_scale*np.einsum('fij,fj->fi', R_wc[mi], obj_p)
    timeline = np.arange(source_frames[0], source_frames[-1]+1)
    obj_dense_R = rotation_interp(source_frames, object_anchor_R, timeline)
    obj_dense_p = interp(source_frames, object_anchor_p, timeline)
    # FIX (round2 divergence-456): interpolate the hand in the camera frame and
    # compose with the interpolated map-frame camera, so inter-frame hand
    # motion no longer swings with the object anchors (the previous
    # object-local interpolation gave W10Hz thumb p95 115 px vs <=62 px at
    # anchors when an object anchor drifted).
    jw = dense_hand_world(source_frames, pair_scale*joints, R_wc, C_wc, map_frames, timeline)
    grip_poses = [svd_gripper_pose(j[0], j[4], j[8], 'right') for j in jw]
    gp, gr, gq = map(np.asarray, zip(*grip_poses))
    T_wo = rigid(obj_dense_R, obj_dense_p)
    T_wg = rigid(gr, gp)
    T_go = np.linalg.inv(T_wg) @ T_wo
    local_dense = np.einsum('fij,fki->fkj', T_wo[:, :3, :3], jw - T_wo[:, None, :3, 3])

    labels = json.loads(args.phase_labels.read_text())['states']
    states = np.zeros(len(timeline), dtype=int)
    for i, (first, last) in enumerate(labels.values(), 1):
        states[(timeline >= first) & (timeline < last)] = i
    np.savez_compressed(out/'paired_targets.npz',
                        pos=gp, rot=gr, grip=np.repeat(gq[:, None], 2, axis=1),
                        valid=np.ones(len(timeline), dtype=bool), src_frames=timeline,
                        source_anchor_frames=source_frames, video_fps=30.,
                        grip_states=states, grip_state_names=np.array(['APPROACH', *labels]),
                        R_c2w=rotation_interp(map_frames, R_wc, timeline),
                        t_c2w=interp(map_frames, C_wc, timeline),
                        T_world_gripper=T_wg, T_world_object=T_wo,
                        T_gripper_object=T_go, object_local_joints=local_dense,
                        world_joints=jw)

    canonical_scale = 1. if meta['object_scale_baked'] else float(np.asarray(poses['object_scale']).item())
    mesh_scale = canonical_scale * pair_scale
    if not np.isfinite(mesh_scale) or mesh_scale <= 0:
        raise ValueError(f'Invalid mesh scale: {mesh_scale}')
    for name in ('material.mtl', 'material_0.png'):
        shutil.copyfile(aligned/name, out/name)
    # Preserve the original UVs, faces, and material bindings when baking scale.
    with (aligned/'object_mesh.obj').open() as source, (out/'case_metric.obj').open('w') as target:
        for line in source:
            if line.startswith('v '):
                xyz = [float(v)*mesh_scale for v in line.split()[1:4]]
                line = 'v %.9g %.9g %.9g\n' % tuple(xyz)
            target.write(line)
    mesh = trimesh.load(out/'case_metric.obj', force='mesh', process=False)
    jw_anchor = C_wc[mi][:, None, :] + pair_scale*np.einsum('fij,fkj->fki', R_wc[mi], joints)
    # Slerp at exact knots reproduces the anchor cameras to ~2e-8 m; 1e-6 m
    # (0.001 mm) still guards that interpolation hits every anchor.
    anchor_err = np.max(np.abs(jw[source_frames-timeline[0]]-jw_anchor))
    if anchor_err > 1e-6 or not np.allclose(T_wg@T_go, T_wo, atol=1e-9):
        raise ValueError('Joint or object pose changed relative to the paired reference')
    # Dense hand joints in the object local frame, derived from the world track
    # (kept for the tip-to-mesh evidence below; the hand track itself no longer
    # depends on the object anchors).
    local_dense = np.einsum('fij,fkj->fki', obj_dense_R.transpose(0, 2, 1), jw - obj_dense_p[:, None])
    tips = local_dense[:, [4, 8]].reshape(-1, 3)
    # Exact nearest-triangle distance, evaluated in short chunks to bound memory.
    distances = np.concatenate([
        trimesh.proximity.closest_point_naive(mesh, tips[start:start+8])[1]
        for start in range(0, len(tips), 8)
    ]).reshape(-1, 2)
    floor_z = np.empty(len(timeline))
    for i, (r, p) in enumerate(zip(obj_dense_R, obj_dense_p)):
        floor_z[i] = np.min(mesh.vertices @ r[2]) + p[2]
    carry = (timeline >= labels['LIFT'][0]) & (timeline < labels['PLACE'][0])
    if not carry.any():
        raise ValueError('AGILE pair has no anchors spanning the carry phase')
    metric = {
        **scene,
        'agile_source': str(aligned.resolve()), 'agile_anchor_frames': source_frames.tolist(),
        'paired_frames': [int(timeline[0]), int(timeline[-1])],
        'agile_camera_scale': pair_scale, 'agile_depth_ratio_per_frame': ratios,
        'mesh_scale': mesh_scale, 'mesh_extent_mm': (1000*mesh.extents).tolist(),
        'carry_tips_max_distance_p50_mm': float(np.median(1000*distances[carry].max(1))),
        'carry_tips_max_distance_p95_mm': float(np.quantile(1000*distances[carry].max(1), .95)),
        'carry_frames_both_within_10mm': int((distances[carry].max(1) <= .010).sum()),
        'carry_frames': int(carry.sum()),
        'initial_case_bottom_above_table_mm': 1000*(floor_z[0]-supports['table']['center'][2]),
        'final_case_bottom_above_chair_mm': 1000*(floor_z[-1]-supports['chair']['center'][2]),
        'anchor_object_local_joint_max_error_m': float(anchor_err),
    }
    (out/'geometry.json').write_text(json.dumps(metric, indent=2)+'\n')
    np.savetxt(out/'pair_evidence.csv', np.c_[timeline, states, distances*1000, floor_z],
               fmt=['%d', '%d', '%.4f', '%.4f', '%.6f'], delimiter=',',
               header='source_frame,state,thumb_to_mesh_mm,index_to_mesh_mm,case_bottom_z_m', comments='')
    print(json.dumps(metric, indent=2), flush=True)


if __name__ == '__main__':
    main()
