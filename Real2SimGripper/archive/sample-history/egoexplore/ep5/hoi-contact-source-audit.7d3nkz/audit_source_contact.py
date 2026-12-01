#!/usr/bin/env python3
"""Read-only source-frame audit for the EP5 right-hand contact window."""
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
import trimesh

ROOT = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
EP = ROOT / 'examples/egoexplore/ep5'
OUT = Path(__file__).resolve().parent
SOURCE = EP / 'hoi-source-map.9cR4ka'
EF = Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven')
MOC = Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/smplx/smplx_episode.npz')
RAS_EARLY = EP / 'registration-keyframes.ruwkkg2l'
RAS_LATE = RAS_EARLY / 'full_ras_audit'
MASK_DIR = EP / 'replay-oven-agile.support-high/source_masks'
MESH_PATH = EP / 'replay-oven-agile.stageb-high/release_anchor/seq/object_pose/scaled_mesh.obj'
FIT_EARLY = EP / 'replay-oven-agile.support-high/visible_flask_447_455.json'
FIT_LATE = RAS_LATE / 'visible_flask_pose_track_fits_fast.json'
CAND = np.load(SOURCE / 'source_to_r1_pad_candidates.npz', allow_pickle=True)
XYZ = np.load(EF / 'hands/joint_xyz_cam.npy', mmap_mode='r')
UV = np.load(EF / 'hands/joint_uv.npy', mmap_mode='r')
UVOK = np.load(EF / 'hands/joint_uv_valid.npy', mmap_mode='r').astype(bool)
KFULL = np.load(EF / 'camera/K_full.npy', mmap_mode='r')
MOCAP = np.load(MOC, allow_pickle=True)
VIDEO = '/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4'
FPS = float(CAND['video_fps'])
FRAMES = [447, 450, 455, 460, 462, 467]

mesh = trimesh.load(MESH_PATH, force='mesh', process=False)
vertices = np.asarray(mesh.vertices, dtype=np.float64)
faces = np.asarray(mesh.faces, dtype=np.int64)
center_local = vertices.mean(axis=0)
vals, axes = np.linalg.eigh(np.cov((vertices - center_local).T))
long_axis = axes[:, int(np.argmax(vals))]
axial = (vertices - center_local) @ long_axis
radial = np.linalg.norm((vertices - center_local) - axial[:, None] * long_axis, axis=1)
lo, hi = float(axial.min()), float(axial.max())
span = hi - lo
# The model's narrower end is used only as an inferred axis landmark.
lo_r = float(np.percentile(radial[axial <= lo + .12 * span], 90))
hi_r = float(np.percentile(radial[axial >= hi - .12 * span], 90))
if lo_r < hi_r:
    long_axis = -long_axis
    lo, hi = -hi, -lo
    axial = -axial
    narrow_side = 'negative-local-PCA-end-reoriented-to-positive-axis'
else:
    narrow_side = 'positive-local-PCA-end'
neck_axis_local = center_local + (hi - .008) * long_axis

ras_e = np.load(RAS_EARLY / 'ras_raw.npz')
ras_l = np.load(RAS_LATE / 'ras_raw.npz')
reg_e = json.loads((RAS_EARLY / 'camera_mount_local_floor_1.json').read_text())
reg_l = json.loads((RAS_LATE / 'camera_mount_local_floor_1.json').read_text())
fit_e = json.loads(FIT_EARLY.read_text())
fit_l = json.loads(FIT_LATE.read_text())['fits']
manual = {int(x['frame']): x for x in fit_e['poses']}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def find_frame(data, frame):
    ids = np.flatnonzero(data['source_frames'] == frame)
    if len(ids) != 1:
        raise AssertionError(f'source RAS frame {frame} count {len(ids)}')
    return int(ids[0])


def proj(points, K):
    points = np.asarray(points, dtype=np.float64)
    q = (K @ points.T).T
    return q[:, :2] / q[:, 2:3]


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    return {'min': round(float(np.min(a)), 4), 'p05': round(float(np.percentile(a, 5)), 4),
            'median': round(float(np.median(a)), 4), 'p95': round(float(np.percentile(a, 95)), 4),
            'max': round(float(np.max(a)), 4)}

# Verify exact source timeline join and preserve both tactile channels.
assert np.all(np.diff(CAND['source_frames']) == 1)
rows = []
for frame in FRAMES:
    ci = frame - int(CAND['source_frames'][0])
    assert int(CAND['source_frames'][ci]) == frame
    matching = np.flatnonzero(MOCAP['video_frame_index'] == frame)
    assert len(matching) == 1, (frame, matching.tolist())
    mi = int(matching[0])
    assert CAND['direct_keypoint_observation'][ci, 1] and not CAND['ef3r_missing_fill'][ci, 1]
    assert abs(float(CAND['ef3r_timestamp_sec'][ci]) - frame / FPS) < .001
    assert int(MOCAP['video_frame_index'][mi]) == frame
    rows.append({
        'source_frame': frame,
        'video_time_sec': round(frame / FPS, 6),
        'ef3r_time_sec': round(float(CAND['ef3r_timestamp_sec'][ci]), 6),
        'right_hand_direct_nonfilled_J0_J4_J8': True,
        'right_accepted_anchor_count': int(CAND['ef3r_accepted_anchor_count'][ci, 1]),
        'right_source_type': str(CAND['selected_source_type'][ci]),
        'right_uv_reprojection_p50_px': round(float(CAND['ef3r_uv_reprojection_p50_px'][ci, 1]), 4),
        'right_uv_reprojection_p95_px': round(float(CAND['ef3r_uv_reprojection_p95_px'][ci, 1]), 4),
        'L4_tactile_zone_counts_left_right': [int(x) for x in CAND['tactile_L4_LR'][ci]],
        'mocap_row0_row1_alpha': [int(CAND['mocap_row0'][ci]), int(CAND['mocap_row1'][ci]),
                                  round(float(CAND['mocap_interp_alpha'][ci]), 4)],
        'right_tip_joint_distance_mm': round(float(np.linalg.norm(XYZ[frame, 1, 4] - XYZ[frame, 1, 8]) * 1000), 3),
    })

mesh_frames = {}
inputs = [SOURCE / 'source_to_r1_pad_candidates.npz', EF / 'hands/joint_xyz_cam.npy',
          EF / 'hands/joint_uv.npy', EF / 'hands/joint_uv_valid.npy', EF / 'camera/K_full.npy',
          MOC, RAS_EARLY / 'ras_raw.npz', RAS_EARLY / 'camera_mount_local_floor_1.json',
          RAS_LATE / 'ras_raw.npz', RAS_LATE / 'camera_mount_local_floor_1.json',
          FIT_EARLY, FIT_LATE, MESH_PATH]
for frame in FRAMES:
    if frame in (447, 450, 455, 462):
        ras, reg, ras_tag = ras_e, reg_e, 'registration-keyframes.ruwkkg2l/ras_raw.npz'
    else:
        ras, reg, ras_tag = ras_l, reg_l, 'registration-keyframes.ruwkkg2l/full_ras_audit/ras_raw.npz'
    ri = find_frame(ras, frame)
    rgb = ras['rgb'][ri].copy()
    K = np.asarray(ras['K_mean'], dtype=np.float64)
    w2c = np.asarray(ras['w2c'][ri], dtype=np.float64)
    R_floor = np.asarray(reg['rotation'], dtype=np.float64)
    t_floor = np.asarray(reg['translation'], dtype=np.float64)
    scale_floor = float(reg['scale'])
    R_cam_to_world = R_floor @ w2c[:3, :3].T
    camera_world = scale_floor * R_floor @ (-w2c[:3, :3].T @ w2c[:3, 3]) + t_floor
    hand = np.asarray(XYZ[frame, 1, [0, 4, 8]], dtype=np.float64)
    hand_uv = proj(hand, K)
    frame_row = next(x for x in rows if x['source_frame'] == frame)
    frame_row['ras_source'] = ras_tag
    frame_row['ras_row'] = ri
    frame_row['rgb_size_wh'] = [int(rgb.shape[1]), int(rgb.shape[0])]
    frame_row['right_J0_J4_J8_projection_px'] = np.round(hand_uv, 2).tolist()
    frame_row['ef3r_observed_J0_J4_J8_uv_px'] = np.round(UV[frame, 1, [0, 4, 8]], 2).tolist()
    frame_row['ras_projection_K'] = K.tolist()
    frame_row['same_frame_flask_pose_available'] = frame != 462
    frame_row['pose_source'] = None

    mask = None
    poses = []
    if frame in manual:
        mfile = MASK_DIR / f'F{frame}_sam3_candidates.npz'
        mask_data = np.load(mfile)
        mask = mask_data['masks'][0].astype(bool)
        pose_row = manual[frame]
        frame_row['pose_source'] = 'same-frame visible-strip SAM3 mask, fixed metric flask mesh; hand not used in fit'
        for ci_pose, candidate in enumerate(pose_row['candidates']):
            poses.append({'candidate': ci_pose,
                          'visible_strip_iou': float(candidate['visible_strip_iou']),
                          'fit_objective': float(candidate['fit_objective']),
                          'T_world_from_mesh': np.asarray(candidate['T_world_from_scaled_mesh'], dtype=np.float64)})
    elif frame in (460, 467):
        candidate = fit_l[str(frame)]
        frame_row['pose_source'] = 'same-frame fast convex-hull silhouette fit, fixed scale; hand not used in fit'
        poses.append({'candidate': 0,
                      'visible_strip_iou': float(candidate['silhouette_hull_iou']),
                      'fit_objective': float(candidate['objective']),
                      'T_world_from_mesh': np.asarray(candidate['T_metric_from_scaled_local'], dtype=np.float64)})

    for pose in poses:
        T = pose['T_world_from_mesh']
        R_obj, t_obj = T[:3, :3], T[:3, 3]
        world_vertices = vertices @ R_obj.T + t_obj
        mesh_camera_vertices = (world_vertices - camera_world) @ R_cam_to_world
        mesh_camera = trimesh.Trimesh(vertices=mesh_camera_vertices, faces=faces, process=False)
        close, dist, tri = trimesh.proximity.closest_point_naive(mesh_camera, hand)
        hand_world = hand @ R_cam_to_world.T + camera_world
        hand_local = (hand_world - t_obj) @ R_obj
        close_world = close @ R_cam_to_world.T + camera_world
        close_local = (close_world - t_obj) @ R_obj
        axis_world = R_obj @ long_axis
        axis_cam = R_cam_to_world.T @ axis_world
        axis_origin_world = R_obj @ center_local + t_obj
        axis_origin_cam = R_cam_to_world.T @ (axis_origin_world - camera_world)
        neck_world = R_obj @ neck_axis_local + t_obj
        neck_cam = R_cam_to_world.T @ (neck_world - camera_world)
        tip_axis = (hand_local - center_local) @ long_axis
        tip_radial = np.linalg.norm((hand_local - center_local) - tip_axis[:, None] * long_axis, axis=1)
        grasp_axis = hand_local[2] - hand_local[1]
        angle = float(np.degrees(np.arccos(np.clip(abs(np.dot(grasp_axis / np.linalg.norm(grasp_axis), long_axis)), 0, 1))))
        pose_out = {
            'candidate': pose['candidate'],
            'silhouette_iou': round(pose['visible_strip_iou'], 6),
            'fit_objective': round(pose['fit_objective'], 6),
            'tip_J0_J4_J8_to_nearest_mesh_triangle_mm': np.round(dist * 1000, 3).tolist(),
            'nearest_triangle_ids_J0_J4_J8': tri.astype(int).tolist(),
            'nearest_mesh_surface_point_local_xyz_mm_J0_J4_J8': np.round(close_local * 1000, 2).tolist(),
            'right_J0_J4_J8_flask_local_xyz_mm': np.round(hand_local * 1000, 2).tolist(),
            'J4_J8_axial_offset_from_inferred_narrow_end_mm': np.round((tip_axis[1:] - hi) * 1000, 2).tolist(),
            'J4_J8_radial_offset_from_inferred_long_axis_mm': np.round(tip_radial[1:] * 1000, 2).tolist(),
            'J4_to_J8_vs_flask_long_axis_deg': round(angle, 3),
            'flask_axis_camera_origin_xyz_m': np.round(axis_origin_cam, 5).tolist(),
            'flask_axis_camera_direction': np.round(axis_cam, 5).tolist(),
            'inferred_narrow_end_camera_xyz_m': np.round(neck_cam, 5).tolist(),
            'inferred_narrow_end_projection_px': np.round(proj(neck_cam[None], K)[0], 2).tolist(),
            'flask_axis_origin_projection_px': np.round(proj(axis_origin_cam[None], K)[0], 2).tolist(),
        }
        pose['metrics'] = pose_out

    frame_row['same_frame_pose_candidates'] = [p['metrics'] for p in poses]
    if poses:
        chosen = poses[0]
        frame_row['selected_pose_candidate_for_overlay'] = int(chosen['candidate'])
        chosen_T = chosen['T_world_from_mesh']
    else:
        chosen_T = None

    # Source frame with the existing SAM3 object mask and source-to-camera joint overlay.
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if mask is not None:
        mask = cv2.resize(mask.astype(np.uint8), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        orange = np.zeros_like(image)
        orange[:] = (30, 125, 240)
        image[mask] = (0.55 * image[mask] + 0.45 * orange[mask]).astype(np.uint8)
        frame_row['source_mask_pixel_count_at_rgb_size'] = int(mask.sum())
    if chosen_T is not None:
        R_obj, t_obj = chosen_T[:3, :3], chosen_T[:3, 3]
        world_vertices = vertices @ R_obj.T + t_obj
        mesh_camera_vertices = (world_vertices - camera_world) @ R_cam_to_world
        z_ok = mesh_camera_vertices[:, 2] > 1e-4
        hull = cv2.convexHull(np.round(proj(mesh_camera_vertices[z_ok], K)).astype(np.float32))
        cv2.polylines(image, [np.round(hull).astype(np.int32)], True, (0, 220, 255), 2, cv2.LINE_AA)
        axis_world = R_obj @ long_axis
        axis_origin_world = R_obj @ center_local + t_obj
        axis_pts_world = np.stack([axis_origin_world - .07 * axis_world, axis_origin_world + .07 * axis_world])
        axis_pts_cam = (axis_pts_world - camera_world) @ R_cam_to_world
        axis_uv = np.round(proj(axis_pts_cam, K)).astype(int)
        cv2.line(image, tuple(axis_uv[0]), tuple(axis_uv[1]), (255, 240, 0), 2, cv2.LINE_AA)
        neck_world = R_obj @ neck_axis_local + t_obj
        neck_cam = R_cam_to_world.T @ (neck_world - camera_world)
        neck_uv = np.round(proj(neck_cam[None], K)[0]).astype(int)
        cv2.circle(image, tuple(neck_uv), 6, (0, 128, 255), 2, cv2.LINE_AA)
        cv2.putText(image, 'model narrow end (inferred)', (neck_uv[0] + 8, neck_uv[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 128, 255), 1, cv2.LINE_AA)
    colors = [(245, 245, 245), (255, 0, 255), (50, 240, 100)]
    labels = ['J0 wrist', 'J4 thumb', 'J8 index']
    pts = np.round(hand_uv).astype(int)
    for point, color, label in zip(pts, colors, labels):
        cv2.circle(image, tuple(point), 5, color, -1, cv2.LINE_AA)
        cv2.putText(image, label, (point[0] + 5, point[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
    cv2.line(image, tuple(pts[1]), tuple(pts[2]), (220, 80, 40), 2, cv2.LINE_AA)
    status = 'NO same-frame bottle pose' if chosen_T is None else 'source silhouette fit; pose independent of hand'
    cv2.putText(image, f'F{frame} | right EF3R direct | {status}', (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 2, cv2.LINE_AA)
    OUT.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(OUT / f'F{frame:03d}_source_reprojection.jpg'), image)

# 3-by-2 overview; source frame numbers are written on each image.
panels = [cv2.imread(str(OUT / f'F{f:03d}_source_reprojection.jpg')) for f in FRAMES]
montage = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
assert cv2.imwrite(str(OUT / 'F447_F467_contact_source_reprojection.jpg'), montage)

report = {
    'scope': 'Read-only EP5 same-source contact evidence. No source arrays, shared code, frozen calibrated pair, carry grasp, or upright release physics were changed.',
    'source_video': VIDEO,
    'source_video_sha256': '36a8f86c1c218939f60dd9012d94d0efea7323ac3b6bca8cb6c2ad344bdc8627',
    'frame_map': 'Exact video frame ID == EF3R timeline index; exact matching `video_frame_index` tactile row verified for every reported frame. Source RAS RGB is the same source video at the listed frame; K and w2c come from that RAS frame.',
    'hand_reference': 'EgoFound3R metric `joint_xyz_cam`; J0 wrist, J4 thumb tip, J8 index tip. Right side slot=1. Values are decoded keypoint centers, not a skin mesh or R1 pad origin.',
    'object_reference': 'Existing fixed-scale flask mesh and same-frame source-mask-only silhouette fits. 447/450/455 use selected SAM3 mask and visible strip; 460/467 use saved same-frame fast convex-hull fit. The fit never used the hand. F462 has no same-frame bottle pose fit and is intentionally not interpolated.',
    'inferred_mesh_axis': {
        'method': 'principal long axis of fixed metric object mesh; local narrow end selected from mesh end cross-section radii; geometry prior only',
        'long_axis_eigenvalues': np.round(vals, 9).tolist(),
        'narrow_end_side': narrow_side,
        'mesh_end_radial_p90_mm': [round(lo_r * 1000, 3), round(hi_r * 1000, 3)],
        'local_narrow_end_point_mm': np.round(neck_axis_local * 1000, 3).tolist(),
        'limitation': 'The source silhouette fit only scores a partial visible band and the neck may be occluded; this is not an independently observed neck contact point.'
    },
    'frames': rows,
    'source_visual_contact_readback': {
        'F447_455': 'Source frames show both hands at the bottle; right L4 is active and the bottle is partially hidden by glove/reflection. The silhouette/mesh supplies position and orientation candidates only.',
        'F462': 'Parent visually confirmed right glove wraps the same bottle and co-moves during extraction; right L4 has 7 active zones. This confirms human-right/object contact identity at this frame, not a precise thumb/index-to-neck contact location.',
        'F460_467': 'Saved same-frame overlay places EF3R J4/J8 on/near the visible bottle silhouette, but the bottle neck axis is inferred from a partial/occluded convex-hull fit.'
    },
    'inputs_sha256': {str(p): sha(p) for p in inputs},
    'outputs': ['F447_F467_contact_source_reprojection.jpg'] + [f'F{f:03d}_source_reprojection.jpg' for f in FRAMES]
}
(OUT / 'contact_source_audit.json').write_text(json.dumps(report, indent=2) + '\n')
print('wrote', OUT / 'contact_source_audit.json')
for r in rows:
    if r['same_frame_pose_candidates']:
        p = r['same_frame_pose_candidates'][0]
        print(r['source_frame'], 'IoU', p['silhouette_iou'], 'J4/J8 triangles mm', p['tip_J0_J4_J8_to_nearest_mesh_triangle_mm'][1:],
              'local J4/J8 mm', p['right_J0_J4_J8_flask_local_xyz_mm'][1:])
    else:
        print(r['source_frame'], 'no same-frame bottle pose; tactile LR', r['L4_tactile_zone_counts_left_right'])
