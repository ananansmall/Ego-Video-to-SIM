
import argparse
from pathlib import Path
import json
import cv2
import numpy as np
import trimesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

ep = Path(__file__).resolve().parents[1]
root = Path(__file__).resolve().parent
ras_dir = ep / 'registration-keyframes.ruwkkg2l'
ras = np.load(ras_dir / 'ras_raw.npz')
registration = json.loads((ras_dir / 'camera_mount_local_floor_1.json').read_text())
seated = json.loads((ras_dir / 'full_ras_audit/release_pose_silhouette_fit_scale.json').read_text())
pose = np.asarray(seated['metric_transform_from_scaled_mesh'])
mesh = trimesh.load(ep / 'replay-oven-agile.stageb-high/release_anchor/seq/object_pose/scaled_mesh.obj', force='mesh', process=False)
vertices = mesh.convex_hull.vertices
parser = argparse.ArgumentParser()
parser.add_argument("frame", nargs="?", type=int, default=578, choices=(499, 508, 518, 578))
f = parser.parse_args().frame
mask = np.load(root / f'place_anchor/F{f}_sam3_candidates.npz')['masks'][0]
if f != 578:
    reference = json.loads((ras_dir / 'full_ras_audit/F509_common_scale_pose_fit.json').read_text())
    pose = np.asarray(reference['metric_T_from_scaled_local'])
i = int(np.flatnonzero(ras['source_frames'] == f)[0])
K = ras['K_mean']
w2c = ras['w2c'][i]
reg_R = np.asarray(registration['rotation'])
cam_R = reg_R @ w2c[:3,:3].T
cam_p = registration['scale'] * reg_R @ (-w2c[:3,:3].T @ w2c[:3,3]) + registration['translation']

def evaluate(x):
    obj_R = Rotation.from_rotvec(x[3:]).as_matrix() @ pose[:3,:3]
    obj_p = pose[:3,3] + x[:3]
    xyz = (vertices @ obj_R.T + obj_p - cam_p) @ cam_R
    if (xyz[:,2] <= .02).any():
        return 0., None, obj_R, obj_p
    projected = xyz @ K.T
    hull = cv2.convexHull((projected[:,:2] / projected[:,2,None]).astype(np.float32))
    hull = np.rint(hull).astype(np.int32)
    pix = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(pix,hull,1)
    iou = float(np.logical_and(mask,pix).sum() / np.logical_or(mask,pix).sum())
    return iou, hull, obj_R, obj_p

def cost(x):
    return 1 - evaluate(x)[0] + .8 * np.linalg.norm(x[:3]) + .03 * np.linalg.norm(x[3:])

zero = np.zeros(6)
bounds = [(-.04,.04)]*3+[(-.5,.5)]*3 if f == 578 else [(-.20,.20)]*3+[(-.7,.7)]*3
seed = zero.copy()
if f != 578:
    mask_yx = np.column_stack(np.nonzero(mask)).mean(axis=0)
    center = cam_R.T @ (pose[:3,3] - cam_p)
    ray = np.linalg.solve(K, [mask_yx[1], mask_yx[0], 1.])
    seed[:3] = np.clip(cam_R @ (center[2] * ray - center), -.20, .20)
results = [minimize(cost, x, method='Powell', bounds=bounds,
                    options={'maxiter':55,'xtol':1e-6,'ftol':1e-6}) for x in (zero, seed)]
res = min(results, key=lambda r:r.fun)
before, before_hull, *_ = evaluate(zero)
iou, hull, obj_R, obj_p = evaluate(res.x)
obj_cam_R = cam_R.T @ obj_R
obj_cam_p = cam_R.T @ (obj_p - cam_p)
T = np.eye(4)
T[:3,:3] = obj_cam_R
T[:3,3] = obj_cam_p
j = np.load('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven/hands/joint_xyz_cam.npy')[f]
verts_cam = mesh.vertices @ obj_cam_R.T + obj_cam_p
dist = cKDTree(verts_cam).query(j[:,[4,8,12,16,20],:].reshape(-1,3))[0].reshape(2,5)*1000
im = ras['rgb'][i,:,:,::-1].copy()
im[mask] = (im[mask]*.45 + np.array([5,115,235])*.55).astype(np.uint8)
cv2.polylines(im, [before_hull], True, (200,110,245), 1)
cv2.polylines(im, [hull], True, (40,235,250), 2)
cv2.putText(im, f'F{f} fixed-scale fit {before:.3f} to {iou:.3f}', (15,26),0,.65,(255,255,255),2)
cv2.imwrite(str(root/f'place_anchor/F{f}_fixed_scale_pose.jpg'),im)
report = {'frame':f, 'scale_m_per_model_unit':seated['local_scale'], 'ras_row':i,
          'initial_iou':before, 'fitted_iou':iou, 'local_translation_change_mm':float(np.linalg.norm(res.x[:3])*1000),
          'local_rotation_change_deg':float(np.rad2deg(np.linalg.norm(res.x[3:]))),
          'fingertip_vertex_distances_mm_LR':dist.tolist(), 'T_camera_from_scaled_flask':T.tolist(),
          'T_metric_from_scaled_flask':np.block([[obj_R, obj_p[:,None]], [np.array([[0.,0.,0.,1.]])]]).tolist(),
          'scope':f'Exact F{f} SAM3 mask and sparse RAS camera. Fixed-scale silhouette fit seeded from the {"seated pose" if f == 578 else "F509 pose"} in the mocap gauge. Occluded silhouette, depth and contacts still require independent verification.'}
(root/f'place_anchor/F{f}_fixed_scale_pose.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
