"""Compare one registered AGILE export with the hand and object in a frozen R1 pair."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from pipeline.agent3.stage0.stage0_trace import sha256 as digest


def tip_distances(mesh, local_hand):
    # Chunk by frame to bound nearest-triangle query memory.
    return [1000 * trimesh.proximity.closest_point_naive(mesh, hand[[4, 8]])[1]
            for hand in local_hand]


def closing_line_hits(planes, center, axis):
    # Intersect the entire closing line with all convex-hull half-spaces.
    slope = planes[:, :3] @ axis
    offset = planes[:, :3] @ center + planes[:, 3]
    parallel = np.abs(slope) < 1e-10
    if np.any(parallel & (offset > 1e-9)):
        return False
    along = -offset[~parallel] / slope[~parallel]
    return bool(along[slope[~parallel] < 0].max() <= along[slope[~parallel] > 0].min())


def render_anchors(path, camera_file, frames, native_vertices, executed_vertices, hand):
    import cv2
    import imageio.v2 as imageio

    with np.load(camera_file) as cam:
        images, K = cam['rgbd'], cam['intrinsic']
    with imageio.get_writer(path, fps=2, codec='libx264', macro_block_size=2) as writer:
        for i, frame in enumerate(frames):
            rgb = np.clip(images[i, :, :, :3], 0, 255).astype(np.uint8)
            intrinsic = K if K.ndim == 2 else K[i]
            def project(points):
                xyw = points @ intrinsic.T
                return np.rint(xyw[:, :2] / xyw[:, 2:]).astype(np.int32)
            panels = []
            for label, vertices in [('Source RGB', None), ('AGILE estimated box', native_vertices[i]),
                                    ('Execution target box', executed_vertices[i])]:
                panel = rgb.copy()
                if vertices is not None:
                    if np.all(vertices[:, 2] > 0):
                        hull = cv2.convexHull(project(vertices))
                        cv2.polylines(panel, [hull], True, (255, 80, 40), 4)
                    for j in (4, 8):
                        if hand[i, j, 2] > 0:
                            cv2.circle(panel, project(hand[i, [j]])[0], 7, (30, 220, 250), 2)
                view = cv2.resize(panel, (360, round(360 * panel.shape[0] / panel.shape[1])))
                strip = np.zeros((30, 360, 3), np.uint8)
                cv2.putText(strip, f'F{frame}  {label}', (5, 21), cv2.FONT_HERSHEY_SIMPLEX,
                            .57, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(np.vstack((strip, view)))
            writer.append_data(np.hstack(panels))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('aligned', type=Path, help='AGILE export under review')
    ap.add_argument('parent', type=Path, help='historical package named by the execution package')
    ap.add_argument('package', type=Path, help='frozen execution package')
    ap.add_argument('--frame-stride', type=int, required=True, help='source video frames per prediction tick')
    ap.add_argument('--object-track-out', type=Path, help='new sparse Stage 0 object track on a verified match')
    ap.add_argument('--overlay', type=Path, help='same-frame projection MP4 at two observed anchors per second')
    ap.add_argument('--verify-source', type=Path, help='reviewed audit JSON that pins the AGILE assets and frozen package')
    args = ap.parse_args()
    if args.object_track_out and not args.verify_source:
        ap.error('--object-track-out requires --verify-source with a reviewed input receipt')
    native, parent, pkg = args.aligned, args.parent, args.package
    geometry = json.loads((pkg / 'geometry.json').read_text())
    registration = json.loads((parent / 'geometry.json').read_text())
    if digest(parent / 'paired_targets.npz') != geometry['provenance']['frozen_pair_sha256']:
        ap.error('historical pair does not match the execution package provenance')
    meta = json.loads((native / 'export_metadata.json').read_text())
    if meta['coordinates'] != 'opencv-camera-metres' or args.frame_stride < 1:
        ap.error('expected metric OpenCV export and positive source-frame stride')
    with np.load(native / 'camera_data.npz') as cam:
        frames = cam['prediction_frame_ids'] * args.frame_stride
    np.testing.assert_array_equal(frames, registration['agile_anchor_frames'])
    with np.load(native / 'optimized_mano_joints.npz') as hands:
        hand = hands['mano_joints'].astype(float)
        if hand.shape != (len(frames), 1, 21, 3) or not np.isfinite(hand).all():
            ap.error('expected one finite 21-point hand per anchor')
        hand = hand[:, 0]
    with np.load(native / 'object_poses.npz') as poses:
        obj = poses['object_poses_in_cam'].astype(float)
        native_scale = 1. if meta['object_scale_baked'] else float(poses['object_scale'].item())
    with np.load(pkg / 'paired_targets.npz') as pair:
        timeline = pair['src_frames']
        if not np.all(timeline[1:] > timeline[:-1]):
            ap.error('execution source frames must strictly increase')
        i = np.searchsorted(timeline, frames)
        if np.any(i == len(timeline)) or not np.array_equal(timeline[i], frames):
            ap.error('AGILE source frames missing from execution timeline')
        rc, tc = pair['R_c2w'][i], pair['t_c2w'][i]
        final_obj, final_hand = pair['T_world_object'][i], pair['world_joints'][i]
        ids = np.unique(pair['object_ids'][i])
        raw_pad = pair['T_world_pad_retarget'][i] if 'T_world_pad_retarget' in pair else None
    if len(ids) != 1:
        ap.error('expected one identified object across the chosen AGILE export')
    scale = float(registration['agile_camera_scale'])
    predicted_hand = (hand * scale) @ rc.transpose(0, 2, 1) + tc[:, None]
    hand_error = np.linalg.norm(predicted_hand - final_hand, axis=2)
    predicted_obj_R = rc @ obj[:, :3, :3]
    predicted_obj_p = tc + scale * (rc @ obj[:, :3, 3, None])[:, :, 0]
    obj_delta = np.linalg.norm(predicted_obj_p - final_obj[:, :3, 3], axis=1)
    obj_angle = Rotation.from_matrix(predicted_obj_R.transpose(0, 2, 1) @ final_obj[:, :3, :3]).magnitude()
    asset = geometry['objects'][str(ids[0])]
    mesh_file = pkg / asset.get('collision_mesh', asset['mesh'])
    mesh = trimesh.load(mesh_file, force='mesh', process=False, skip_materials=True)
    source_mesh = trimesh.load(native / 'object_mesh.obj', force='mesh', process=False, skip_materials=True)
    source_mesh.apply_scale(scale * native_scale)
    np.testing.assert_array_equal(mesh.faces, source_mesh.faces)
    mesh_error = np.linalg.norm(mesh.vertices-source_mesh.vertices, axis=1).max()
    src_local = scale * ((hand-obj[:, None, :3, 3]) @ obj[:, :3, :3])
    end_local = (final_hand-final_obj[:, None, :3, 3]) @ final_obj[:, :3, :3]
    src_dist = tip_distances(source_mesh, src_local)
    end_dist = tip_distances(mesh, end_local)
    # Same 1 micrometre coordinate tolerance used by build_paired_scene.py at the anchors.
    match = (np.abs(predicted_hand - final_hand).max() <= 1e-6 and mesh_error <= 1e-6)
    rows = [dict(frame=int(f), hand_max_mm=1000*hand_error[k].max(), object_translation_mm=1000*obj_delta[k],
                 object_rotation_deg=np.rad2deg(obj_angle[k]), source_thumb_index_mm=src_dist[k].tolist(),
                 execution_thumb_index_mm=end_dist[k].tolist()) for k, f in enumerate(frames)]
    if raw_pad is not None:
        planes = ConvexHull(source_mesh.vertices).equations
        for k, row in enumerate(rows):
            center = (raw_pad[k, :3, 3] - predicted_obj_p[k]) @ predicted_obj_R[k]
            axis = raw_pad[k, :3, 1] @ predicted_obj_R[k]
            row['raw_pad_center_in_source_object_mm'] = (center*1000).tolist()
            row['raw_closing_line_intersects_source_hull'] = closing_line_hits(planes, center, axis)
    files = ['camera_data.npz', 'object_poses.npz', 'optimized_mano_joints.npz', 'object_mesh.obj', 'export_metadata.json']
    result = dict(registered_hand_and_mesh_match=bool(match), declared_export=Path(registration['agile_source']).parent.name,
                          supplied_export=native.parent.name, camera_scale=scale, mesh_max_mm=1000*mesh_error,
                          native_sha256={f: digest(native/f) for f in files}, parent_geometry_sha256=digest(parent/'geometry.json'),
                          execution_pair_sha256=digest(pkg/'paired_targets.npz'), rows=rows)
    if args.verify_source:
        review = json.loads(args.verify_source.read_text())
        keys = ('native_sha256', 'parent_geometry_sha256', 'execution_pair_sha256')
        identities_match = all(review[k] == result[k] for k in keys)
        result['reviewed_identity_match'] = identities_match and review['registered_hand_and_mesh_match'] is True
        match = match and result['reviewed_identity_match']
    print(json.dumps(result, indent=2, allow_nan=False))
    if match and args.overlay:
        if args.overlay.exists():
            ap.error('overlay already exists')
        native_vertices = source_mesh.vertices @ obj[:, :3, :3].transpose(0, 2, 1) / scale + obj[:, None, :3, 3]
        executed_world = mesh.vertices @ final_obj[:, :3, :3].transpose(0, 2, 1) + final_obj[:, None, :3, 3]
        executed_vertices = ((executed_world - tc[:, None]) @ rc) / scale
        render_anchors(args.overlay, native/'camera_data.npz', frames, native_vertices, executed_vertices, hand)
    if match and args.object_track_out:
        world = np.tile(np.eye(4), (len(frames), 1, 1))
        world[:, :3, :3], world[:, :3, 3] = predicted_obj_R, predicted_obj_p
        with args.object_track_out.open('xb') as dst:
            np.savez_compressed(dst, src_frames=frames, source_anchor_frames=frames,
                                T_world_object=world, object_ids=np.repeat(ids, len(frames)),
                                source_video_sha256=geometry['provenance']['source_video_sha256'],
                                source_object_poses_sha256=digest(native / 'object_poses.npz'))
    return 0 if match else 1


if __name__ == '__main__':
    raise SystemExit(main())
