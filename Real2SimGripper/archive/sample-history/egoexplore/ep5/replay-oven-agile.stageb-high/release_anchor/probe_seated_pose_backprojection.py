
from pathlib import Path
import json

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

ep = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5')
out = ep / 'replay-oven-agile.stageb-high'
ras_dir = ep / 'registration-keyframes.ruwkkg2l/full_ras_audit'
ef3r = Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven')
registration = json.loads((ras_dir / 'camera_mount_local_floor_1.json').read_text())
map_rot = np.asarray(registration['rotation'])
map_offset = np.asarray(registration['translation'])
scale = registration['scale']
fit = json.loads((ras_dir / 'release_pose_silhouette_fit_scale.json').read_text())
seated = np.asarray(fit['metric_transform_from_scaled_mesh'])
mesh = trimesh.load(out / 'release_anchor/seq/object_pose/scaled_mesh.obj', force='mesh', process=False)
camera_joints = np.load(ef3r / 'hands/joint_xyz_cam.npy')
valid = np.load(ef3r / 'hands/valid.npy')
ras = np.load(ras_dir / 'ras_raw.npz')
K = ras['K_mean']
rgb = ras['rgb']
rows = []
panels = []
for frame in (577, 584):
    row = int(np.flatnonzero(ras['source_frames'] == frame)[0])
    w2c = ras['w2c'][row]
    cam_rot = map_rot @ w2c[:3,:3].T
    cam_pos = scale * map_rot @ (-w2c[:3,:3].T @ w2c[:3,3]) + map_offset
    obj_cam = (mesh.vertices @ seated[:3,:3].T + seated[:3,3] - cam_pos) @ cam_rot
    tree = cKDTree(obj_cam)
    assert (obj_cam[:,2] > 0).all() and valid[frame].all()
    obj_pixels = obj_cam @ K.T
    uv = obj_pixels[:,:2] / obj_pixels[:,2,None]
    hull = cv2.convexHull(np.round(uv).astype(np.int32))
    image = np.asarray(rgb[row])
    if image.dtype != np.uint8:
        image = np.clip(np.round(image * 255), 0, 255).astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.polylines(image, [hull], True, (0,235,255), 2)
    for side, color in enumerate(((80,235,80), (215,110,255))):
        xyw = camera_joints[frame,side] @ K.T
        px = np.rint(xyw[:,:2] / xyw[:,2,None]).astype(int)
        for joint in (4,8,12,16,20):
            cv2.circle(image, tuple(px[joint]), 3, color, -1)
    distances = tree.query(camera_joints[frame].reshape(-1,3))[0].reshape(2,21)
    rows.append({'source_frame':frame,'ras_row':row,
                 'left_thumb_index_distance_to_seated_mesh_vertex_mm':(1000*distances[0,[4,8]]).tolist(),
                 'left_fingertip_min_to_seated_mesh_vertex_mm':float(1000*distances[0,[4,8,12,16,20]].min()),
                 'hull_bbox_xywh_px':list(cv2.boundingRect(hull))})
    cv2.putText(image, f'F{frame}  seated pose hypothesis', (10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
    panels.append(image)
cv2.imwrite(str(out / 'release_anchor/seated_pose_backprojection_F577_F584.jpg'), np.concatenate(panels, axis=1))
evidence = {'test':'F584/F708 seated-pose hypothesis projected into exact native full-RAS frames. Fingertips use metric camera XYZ and have no RAS scale applied.',
            'limits':'Pixel or 3D proximity alone does not prove contact, especially under transparent-flask occlusion. F577 has no independent flask mask/pose in this probe.',
            'rows':rows}
(out / 'release_anchor/seated_pose_backprojection.json').write_text(json.dumps(evidence,indent=2)+'\n')
print(json.dumps(evidence, indent=2))
