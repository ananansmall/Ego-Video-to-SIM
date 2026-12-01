#!/usr/bin/env python3
"""Read back source-vs-AGILE F467 geometry and exact native z-buffer contact evidence."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

AGILE = Path('/cto_studio/linzhengan/mano_ws/AGILE')
sys.path.insert(0, str(AGILE))
from optimization.config.config import Config
from optimization.pipelines.trainer import Runner
from optimization.losses.contact import zbuf_contact_loss_simplified

root = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
audit_dir = root / 'examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz'
run_dir = audit_dir / 'agile_f467_contact'
result_dir = run_dir / 'opt_result_cap262144_f24_bin12000_gpu6'
manifest = json.loads((run_dir / 'input_manifest.json').read_text())
source_audit = json.loads((audit_dir / 'contact_source_audit.json').read_text())
out = result_dir / 'aligned'
video_rgb_path = Path(manifest['source_rgb'])
rgb_bgr = cv2.imread(str(video_rgb_path), cv2.IMREAD_COLOR)
if rgb_bgr is None:
    raise FileNotFoundError(video_rgb_path)
H, W = rgb_bgr.shape[:2]
K_np = np.asarray(manifest['camera_K_source_pixels'], dtype=np.float64)
T_initial = np.asarray(manifest['T_camera_from_object'], dtype=np.float64)
pose_npz = np.load(out / 'object_poses.npz')
T_final = np.asarray(pose_npz['object_poses_in_cam'][0], dtype=np.float64)
scale_final = float(np.asarray(pose_npz['object_scale']).reshape(-1)[0])
mano_input = np.load(run_dir / 'seq/hand_processed/optimized_mano_joints.npz')['mano_joints'][0, 0]
mano_final = np.load(out / 'optimized_mano_joints.npz')['mano_joints'][0, 0]
mano_final_xf = np.load(out / 'mano_transforms.npz')
raw_joint_path = Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven/hands/joint_xyz_cam.npy')
raw_xyz = np.load(raw_joint_path, mmap_mode='r')[467, 1]
raw_tip = np.asarray(raw_xyz[[4, 8]], dtype=np.float64)
mesh_path = run_dir / 'seq/object_pose/scaled_mesh.obj'
mesh = trimesh.load(mesh_path, force='mesh', process=False)
if not isinstance(mesh, trimesh.Trimesh):
    raise TypeError(f'Expected one triangulated mesh, got {type(mesh)}')
faces = np.asarray(mesh.faces, dtype=np.int64)
vertices = np.asarray(mesh.vertices, dtype=np.float64)

def apply_T(T, points):
    p = np.asarray(points, dtype=np.float64)
    return p @ T[:3, :3].T + T[:3, 3]

def inverse_T_points(T, points):
    return (np.asarray(points, dtype=np.float64) - T[:3, 3]) @ T[:3, :3]

def point_surface(points_camera, T_cam_obj):
    points_object = inverse_T_points(T_cam_obj, points_camera)
    closest, dist, face_ids = trimesh.proximity.closest_point_naive(mesh, points_object)
    return points_object, np.asarray(dist), np.asarray(face_ids), np.asarray(closest)

def tips_metrics(joints_camera, T_cam_obj):
    points = np.asarray(joints_camera, dtype=np.float64)[[4, 8]]
    points_object, dist, face_ids, closest = point_surface(points, T_cam_obj)
    return {
        'joint_ids': [4, 8],
        'camera_xyz_m': points.tolist(),
        'object_xyz_m': points_object.tolist(),
        'nearest_triangle_distance_mm': (dist * 1000.0).tolist(),
        'nearest_triangle_ids': face_ids.tolist(),
        'nearest_points_object_xyz_m': closest.tolist(),
        'J4_J8_span_mm': float(np.linalg.norm(points[0] - points[1]) * 1000.0),
    }

axis_meta = source_audit['inferred_mesh_axis']
cov = np.cov((vertices - vertices.mean(axis=0)).T)
eigvals, eigvecs = np.linalg.eigh(cov)
axis_local = eigvecs[:, int(np.argmax(eigvals))]
narrow_mm = np.asarray(axis_meta['local_narrow_end_point_mm'], dtype=np.float64)
narrow_local = narrow_mm / 1000.0
mesh_center = vertices.mean(axis=0)
if np.dot(axis_local, narrow_local - mesh_center) < 0:
    axis_local = -axis_local
proj = (vertices - mesh_center) @ axis_local
axis_len = float(proj.max() - proj.min())
def local_axis_metrics(points_camera, T_cam_obj):
    points_obj = inverse_T_points(T_cam_obj, points_camera)
    delta = points_obj - narrow_local
    axial = delta @ axis_local
    radial = np.linalg.norm(delta - axial[:, None] * axis_local[None, :], axis=1)
    return {'axial_from_inferred_narrow_end_mm': (axial * 1000).tolist(),
            'radial_from_inferred_long_axis_mm': (radial * 1000).tolist()}

def rotation_delta_deg(Ra, Rb):
    Rdelta = Rb @ Ra.T
    c = np.clip((np.trace(Rdelta) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))

def project_camera(points):
    p = np.asarray(points, dtype=np.float64)
    z = p[..., 2]
    safe = np.where(np.abs(z) < 1e-8, 1e-8, z)
    return np.stack([K_np[0, 0] * p[..., 0] / safe + K_np[0, 2],
                     K_np[1, 1] * p[..., 1] / safe + K_np[1, 2]], axis=-1)

def projected_mesh_mask(T_cam_obj):
    cam_verts = apply_T(T_cam_obj, vertices)
    z = cam_verts[:, 2]
    uv = project_camera(cam_verts)
    valid = np.all(z[faces] > 0.01, axis=1)
    polys = []
    for tri in uv[faces[valid]]:
        if not np.isfinite(tri).all():
            continue
        if tri[:, 0].max() < -W or tri[:, 0].min() > 2 * W or tri[:, 1].max() < -H or tri[:, 1].min() > 2 * H:
            continue
        polys.append(np.rint(tri).astype(np.int32).reshape(-1, 1, 2))
    mask = np.zeros((H, W), np.uint8)
    if polys:
        cv2.fillPoly(mask, polys, 255)
    return mask

mask_source = Path(manifest['same_frame_object_mask_source'])
sam_npz = np.load(mask_source, allow_pickle=True)
source_mask_small = np.asarray(sam_npz['f467'][6]).squeeze()
source_mask = cv2.resize((source_mask_small > 0).astype(np.uint8) * 255,
                         (W, H), interpolation=cv2.INTER_NEAREST)
def iou(a, b):
    aa = a > 0
    bb = b > 0
    inter = int(np.count_nonzero(aa & bb))
    union = int(np.count_nonzero(aa | bb))
    return inter / union if union else 0.0
mask_initial = projected_mesh_mask(T_initial)
mask_final = projected_mesh_mask(T_final)

# Re-run only the native renderer/contact readback on the unchanged input frame.
# It uses the same image size, K, 24-layer buffers and renderer pixel cap as training.
values = json.loads((AGILE / 'configs/ho3d.json').read_text())
values.update(
    data_dir=str(run_dir / 'seq'),
    result_dir=str(result_dir),
    mano_model_path=str(AGILE / 'data/MANO'),
    start_frame=0,
    end_frame=-1,
    optimize_object_scale=False,
    initial_object_scale=1.0,
    object_contact_loss=True,
    object_feature_loss=False,
    rasterization_image_size=384,
    rasterization_faces_per_pixel=24,
    rasterization_max_faces_per_bin=12000,
)
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.22, 0)
runner = Runner(Config(**values))
runner.optimized_obj_scale.requires_grad_(False)
frame = runner.trainset[0]
K = frame['K'].unsqueeze(0).to(runner.device)
data = runner.prepare_frame_data(0, 'object')
eye = torch.eye(4, device=runner.device).unsqueeze(0)

# Use AGILE's final fixed-orientation hand transform for both object poses so
# the before/after comparison isolates the object refinement.
global_R = frame['mano_global_orient'].reshape(-1, 3, 3)[0].to(runner.device)
final_hand_t = torch.as_tensor(mano_final_xf['translations'][0], dtype=torch.float32, device=runner.device)
runner.set_hand_base_pose(0, global_R, final_hand_t, compute_mano=True)
hand_output = runner.render_meshes(
    camtoworlds=eye, Ks=K, height=H, width=W, frame_id=0,
    render_objects=['hand'], hard_rasterization=True,
)
hand_zbuf = hand_output['zbuf'].detach()
hand_render = runner.scene_renderer.get_mesh_object('hand')
hand_render_joints = hand_render.current_joints.detach().cpu().numpy()
# Confirm the rerendered MANO vertices reproduce saved final joint coordinates.
joint_reproduction_mm = float(np.linalg.norm(hand_render_joints.reshape(-1, 21, 3)[0] - mano_final) * 1000.0)

def contact_readback(T_cam_obj):
    R = torch.as_tensor(T_cam_obj[:3, :3], dtype=torch.float32, device=runner.device)
    t = torch.as_tensor(T_cam_obj[:3, 3], dtype=torch.float32, device=runner.device)
    runner.set_obj_base_pose(0, R, t)
    obj = runner.render_meshes(
        camtoworlds=eye, Ks=K, height=H, width=W, frame_id=0,
        render_objects=['object'], require_normal=False,
    )
    hand_mask = data['hand_mask'].bool()
    object_mask = data['object_mask'].bool()
    hand_occ_obj = hand_mask & (obj['alpha'][0, ..., 0] > 1e-3)
    obj_occ_hand = object_mask & (hand_zbuf[0, ..., 0] > 0)
    loss, info = zbuf_contact_loss_simplified(
        hand_zbuf[0], obj['zbuf'][0], hand_occ_obj.detach(), obj_occ_hand.detach(),
        cam_K=None,
    )
    color = info['debug_color']
    valid = color.abs().sum(dim=-1) > 0
    red = color[..., 0] > 0
    green = color[..., 1] > 0
    dist = info['dist_map'][valid]
    return {
        'contact_loss': float(loss.detach().cpu()),
        'valid_contact_pixels': int(valid.sum().item()),
        'hand_occludes_object_pixels': int(red.sum().item()),
        'object_occludes_hand_pixels': int(green.sum().item()),
        'mean_abs_surface_gap_mm': float(dist.abs().mean().detach().cpu() * 1000.0) if dist.numel() else None,
        'p95_abs_surface_gap_mm': float(torch.quantile(dist.abs(), 0.95).detach().cpu() * 1000.0) if dist.numel() else None,
    }, valid.detach().cpu().numpy()

contact_before, valid_before = contact_readback(T_initial)
contact_after, valid_after = contact_readback(T_final)

# Reprojection of final MANO joints against the same exact-frame 2D observations.
uv_gt = frame['mano_joints_2d'].reshape(-1, 21, 2)[0].detach().cpu().numpy()
uv_in = project_camera(mano_input)
uv_out = project_camera(mano_final)
err_in = np.linalg.norm(uv_in - uv_gt, axis=1)
err_out = np.linalg.norm(uv_out - uv_gt, axis=1)

raw_initial = tips_metrics(raw_xyz, T_initial)
raw_final = tips_metrics(raw_xyz, T_final)
mano_input_initial = tips_metrics(mano_input, T_initial)
mano_final_initial = tips_metrics(mano_final, T_initial)
mano_final_after = tips_metrics(mano_final, T_final)
axis_raw_initial = local_axis_metrics(np.asarray(raw_xyz)[[4, 8]], T_initial)
axis_raw_final = local_axis_metrics(np.asarray(raw_xyz)[[4, 8]], T_final)
axis_mano_final_initial = local_axis_metrics(mano_final[[4, 8]], T_initial)
axis_mano_final_after = local_axis_metrics(mano_final[[4, 8]], T_final)

obj_t_delta = float(np.linalg.norm(T_final[:3, 3] - T_initial[:3, 3]) * 1000.0)
obj_angle_delta = rotation_delta_deg(T_initial[:3, :3], T_final[:3, :3])
output = {
    'scope': 'One F467 source-frame AGILE HOI diagnostic. No R1 pair or shared source was changed. Geometry/contact values use the same fixed metric textured flask mesh and source-camera frame.',
    'source_frame': 467,
    'source_video_sha256': manifest['source_video_sha256'],
    'renderer': {'input_hw': [H, W], 'actual_render_hw': [362, 720],
                 'render_max_pixels': 262144, 'faces_per_pixel': 24,
                 'max_faces_per_bin': 12000, 'bin_overflow_warnings': 0,
                 'mesh_faces_for_distance': int(len(faces)),
                 'object_scale_before_after': [1.0, scale_final]},
    'object_pose_change': {
        'translation_delta_mm': obj_t_delta,
        'rotation_delta_deg': obj_angle_delta,
        'initial_T_camera_object': T_initial.tolist(),
        'final_T_camera_object': T_final.tolist(),
    },
    'silhouette_iou_to_same_source_SAM3_candidate6': {
        'independent_initial_pose': iou(mask_initial, source_mask),
        'AGILE_final_pose': iou(mask_final, source_mask),
        'source_candidate': 6,
        'mask_derived_pose_not_hand_fit': True,
    },
    'source_EF3R_raw_J4_J8_to_same_fixed_mesh': {
        'before_independent_object_pose': raw_initial,
        'after_AGILE_object_pose': raw_final,
        'flask_local_axis_before': axis_raw_initial,
        'flask_local_axis_after': axis_raw_final,
        'note': 'J4/J8 are decoded joint centers; nearest triangle is not skin-contact truth. The long/narrow axis is inferred from mesh PCA, not independently visible neck evidence.',
    },
    'AGILE_MANO_J4_J8_to_same_fixed_mesh': {
        'input_MANO_fit_before_object_optimization': mano_input_initial,
        'final_MANO_hand_vs_independent_initial_object_pose': mano_final_initial,
        'final_MANO_hand_vs_AGILE_final_object_pose': mano_final_after,
        'flask_local_axis_final_hand_initial_object': axis_mano_final_initial,
        'flask_local_axis_final_hand_final_object': axis_mano_final_after,
        'saved_final_MANO_joint_reproduction_error_mm': joint_reproduction_mm,
        'input_2D_reprojection_p50_p95_px': [float(np.percentile(err_in, 50)), float(np.percentile(err_in, 95))],
        'final_2D_reprojection_p50_p95_px': [float(np.percentile(err_out, 50)), float(np.percentile(err_out, 95))],
    },
    'native_zbuffer_contact_readback_same_hand_before_after_object_refinement': {
        'before_independent_object_pose': contact_before,
        'after_AGILE_final_object_pose': contact_after,
        'method': 'AGILE zbuf_contact_loss_simplified; hand/object occlusion masks and front/back 24-layer z buffers rendered at 362x720 then upsampled to the exact 970x1920 source frame.',
    },
    'contact_geometry_gate': {
        'source_right_hand_contact_identity': 'supported at F467 by same-hand flask co-motion and tactile/source RGB',
        'precise_human_neck_contact_patch': 'unverified; glove/reflection occlude it',
        'neck_axis': 'not independently visible; mesh-PCA inferred only',
        'R1_target_acceptance': 'not accepted; no source-supported neck-axis/contact patch and no physical A/B using this new single-frame target',
    },
}
out_json = audit_dir / 'f467_agile_contact_readback.json'
out_json.write_text(json.dumps(output, indent=2) + '\n')

def project_mesh(T_cam_obj):
    cam = apply_T(T_cam_obj, vertices)
    return cam, project_camera(cam)
def draw_panel(pose, title, joints, contact_mask, fill_color):
    panel = rgb_bgr.copy()
    sil = projected_mesh_mask(pose)
    tint = np.zeros_like(panel)
    tint[sil > 0] = fill_color
    panel = cv2.addWeighted(panel, 0.78, tint, 0.22, 0)
    contours, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel, contours, -1, fill_color, 2)
    src_contours, _ = cv2.findContours(source_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel, src_contours, -1, (0, 255, 255), 2)
    axis_cam = apply_T(pose, np.stack([mesh_center + axis_local * proj.min(), mesh_center + axis_local * proj.max()]))
    axis_uv = np.rint(project_camera(axis_cam)).astype(int)
    cv2.arrowedLine(panel, tuple(axis_uv[0]), tuple(axis_uv[1]), (0, 165, 255), 3, tipLength=0.04)
    if joints is not None:
        for idx, color, label in [(4, (0,255,0), 'MANO thumb'), (8, (0,255,0), 'MANO index')]:
            uv = tuple(np.rint(project_camera(joints[idx])).astype(int))
            cv2.circle(panel, uv, 8, color, -1)
            cv2.putText(panel, label, (uv[0]+8, uv[1]-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    for idx, color, label in [(4,(255,0,255),'EF3R thumb'),(8,(255,0,255),'EF3R index')]:
        uv = tuple(np.rint(project_camera(raw_xyz[idx])).astype(int))
        cv2.drawMarker(panel, uv, color, cv2.MARKER_CROSS, 22, 3)
        cv2.putText(panel, label, (uv[0]+8, uv[1]+22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    if contact_mask is not None:
        overlay = np.zeros_like(panel)
        overlay[contact_mask] = (0, 0, 255)
        panel = cv2.addWeighted(panel, 0.82, overlay, 0.45, 0)
    cv2.rectangle(panel, (0,0), (W,56), (0,0,0), -1)
    cv2.putText(panel, title, (18,38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    return panel

left = draw_panel(T_initial, f'F467 before object HOI refinement | IoU {iou(mask_initial, source_mask):.3f} | contact {contact_before["valid_contact_pixels"]} px', mano_final, valid_before, (255,140,0))
right = draw_panel(T_final, f'F467 after AGILE object/contact refinement | IoU {iou(mask_final, source_mask):.3f} | contact {contact_after["valid_contact_pixels"]} px', mano_final, valid_after, (0,140,255))
montage = np.concatenate([left, right], axis=1)
cv2.imwrite(str(audit_dir / 'F467_AGILE_before_after_contact_overlay.jpg'), montage, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(json.dumps({
    'readback_json': str(out_json),
    'overlay': str(audit_dir / 'F467_AGILE_before_after_contact_overlay.jpg'),
    'translation_delta_mm': obj_t_delta,
    'rotation_delta_deg': obj_angle_delta,
    'silhouette_iou_before_after': [iou(mask_initial, source_mask), iou(mask_final, source_mask)],
    'tips_before_source_raw_mm': raw_initial['nearest_triangle_distance_mm'],
    'tips_after_source_raw_mm': raw_final['nearest_triangle_distance_mm'],
    'tips_before_final_mano_mm': mano_final_initial['nearest_triangle_distance_mm'],
    'tips_after_final_mano_mm': mano_final_after['nearest_triangle_distance_mm'],
    'contact_before_after': [contact_before, contact_after],
    'scale_final': scale_final,
}, indent=2))
if torch.cuda.is_available():
    torch.cuda.synchronize(0)
    print('cuda_peak_allocated_bytes', torch.cuda.max_memory_allocated(0))
