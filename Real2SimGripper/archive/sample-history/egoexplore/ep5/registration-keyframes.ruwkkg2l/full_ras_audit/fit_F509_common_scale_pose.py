from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
import trimesh

assets=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/actual-flask-sam3d-20261112')
raw=np.load('ras_raw.npz')
release=json.load(open('release_pose_silhouette_fit_scale.json'))
mount=json.load(open('camera_mount_local_floor_1.json'))
R,t,s=np.array(mount['rotation']),np.array(mount['translation']),mount['scale']
metric_scale=release['local_scale']
i=int(np.flatnonzero(raw['source_frames']==509)[0])
ext=raw['w2c'][i]
K=raw['K_mean']
native=np.load(assets/'flask_F509_sam3d_T_ras.npy')
mask=np.load(assets/'selected_flask_mask.npz')['mask']>0
mesh=next(iter(trimesh.load(assets/'flask_F509_sam3d_local.glb',force='scene').geometry.values()))
v=mesh.convex_hull.vertices
native_cam=ext@native
r0=native_cam[:3,:3]/np.linalg.norm(native_cam[:3,0])
scale_ras=metric_scale/s
center0=native_cam[:3,3]*scale_ras/np.linalg.norm(native_cam[:3,0])

def project(x):
    r=Rotation.from_rotvec(x[3:]).as_matrix()@r0
    center=center0+x[:3]
    pts=scale_ras*(v@r.T)+center
    if np.any(pts[:,2]<.03):
        return 0.,None,r,center
    p=pts@K.T
    hull=np.rint(cv2.convexHull((p[:,:2]/p[:,2:]).astype(np.float32)).reshape(-1,2)).astype(np.int32)
    im=np.zeros(mask.shape,np.uint8)
    cv2.fillConvexPoly(im,hull,1)
    iou=np.count_nonzero(im&mask)/np.count_nonzero(im|mask)
    return iou,hull,r,center

def objective(x):
    return 1.-project(x)[0]+.35*np.linalg.norm(x[:3])+.015*np.linalg.norm(x[3:])
bounds=[(-.06,.06),(-.06,.06),(-.10,.13)]+[(-.6,.6)]*3
res=minimize(objective,np.zeros(6),method='Powell',bounds=bounds,options={'maxiter':75,'ftol':1e-6,'xtol':1e-5})
iou,hull,r,center=project(res.x)
c2w=np.linalg.inv(ext)
metric_T=np.eye(4)
metric_T[:3,:3]=R@c2w[:3,:3]@r
metric_T[:3,3]=s*R@(c2w[:3,:3]@center+c2w[:3,3])+t
p=Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/smplx/smplx_episode.npz')
m=np.load(p)
candidates=np.flatnonzero(m['video_frame_index']==509)
row=candidates[np.argmin(np.abs(m['video_time_offset_s'][candidates]))]
tr=m['tracker_position'][row,1:3][:,[0,2,1]]*np.array([1,-1,1])+np.array([0,0,-m['ground_y_m']])
h=metric_T[:3,3]
result=dict(source_frame=509,silhouette_iou=iou, initial_common_scale_iou=project(np.zeros(6))[0],
            scale_m_per_unit=metric_scale, metric_T_from_scaled_local=metric_T.tolist(), tilt_deg=float(np.degrees(np.arccos(metric_T[2,1]))),
            raw_camera_pose_prior_distance_delta_m=(center-native_cam[:3,3]).tolist(),
            mocap_wrist_center_distance_mm=(np.linalg.norm(tr-h,axis=1)*1000).tolist(),
            pose_scope='F509 only, fixed common scale from release, no AGILE or physical validation')
Path('F509_common_scale_pose_fit.json').write_text(json.dumps(result,indent=2)+'\n')
np.save('F509_common_scale_T_metric.npy',metric_T)
im=raw['rgb'][i,:,:,::-1].copy()
im[mask]=(.4*im[mask]+.6*np.array([30,50,220])).astype(np.uint8)
cv2.polylines(im,[hull],True,(70,255,245),2,cv2.LINE_AA)
cv2.putText(im,f'F509 | projected mesh IoU {iou:.3f}',(12,22),0,.6,(255,255,255),2,cv2.LINE_AA)
cv2.imwrite('F509_common_scale_pose_fit.jpg',im)
print(result)
