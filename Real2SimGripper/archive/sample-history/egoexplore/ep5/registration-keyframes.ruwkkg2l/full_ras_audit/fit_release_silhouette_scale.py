from pathlib import Path
import json

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
import trimesh

out=Path.cwd()
assets=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/actual-flask-sam3d-20261112')
z=np.load(out/'ras_raw.npz')
frames=z['source_frames']
K=z['K_mean']
ext=z['w2c']
scale_json=json.load(open('camera_mount_local_floor_1.json'))
scale=scale_json['scale']
R=np.array(scale_json['rotation'])
t=np.array(scale_json['translation'])
masks=np.load(assets/'sam3_candidates.npz')
stage2rgb=z['rgb']
mesh=next(iter(trimesh.load(assets/'flask_F509_sam3d_local.glb',force='scene').geometry.values()))
vertices=mesh.convex_hull.vertices
local_scale=.20273264368082544
y0=vertices[:,1].min()
base=np.array([[1,0,0],[0,0,-1],[0,1,0]])
data=[]
for f in [584,708]:
    i=int(np.flatnonzero(frames==f)[0])
    ma=masks[f'f{f}_positive']
    if ma.ndim==4: ma=ma[:,0]
    ma=ma[np.argmax(ma.sum(axis=(1,2)))]>0
    data.append((f,i,ma))

def project(parameters):
    x,y,z0,yaw,local_scale=parameters
    rot=Rotation.from_euler('z',yaw).as_matrix()@base
    body=local_scale*((vertices-[0,y0,0])@rot.T)+[x,y,z0]
    p_ras=(body-t)@R/scale
    ious=[]
    poly=[]
    for f,i,truth in data:
        pc=p_ras@ext[i,:3,:3].T+ext[i,:3,3]
        uv=pc@K.T
        pix=(uv[:,:2]/uv[:,2:]).astype(np.float32)
        hull=cv2.convexHull(pix).reshape(-1,2)
        pred=np.zeros(truth.shape,np.uint8)
        cv2.fillConvexPoly(pred,np.rint(hull).astype(np.int32),1)
        ious.append(float(np.logical_and(pred,truth).sum()/np.logical_or(pred,truth).sum()))
        poly.append(np.rint(hull).astype(np.int32))
    return np.array(ious),poly,rot

initial=np.array([-5.14451,1.23748,.754,0.,.175])
bounds=[(-5.170,-5.119),(1.212,1.265),(.741,.768),(-np.pi,np.pi),(.14,.23)]
def objective(x):
    iou,*_=project(x)
    prior=abs(x[2]-.754)*2.+np.linalg.norm(x[:2]-initial[:2])*.25
    return (1.-iou).mean()+prior
res=minimize(objective,initial,method='Powell',bounds=bounds,options={'maxiter':60,'ftol':1e-5,'xtol':1e-5})
iou,polys,rot=project(res.x)
baseline_iou=project(np.r_[initial[:4],local_scale])[0]
local_scale=float(res.x[-1])
T=np.eye(4)
T[:3,:3]=rot
T[:3,3]=res.x[:3]-rot@np.array([0.,local_scale*y0,0.])
np.save('release_T_metric_from_scaled_flask_local_fit_scale.npy',T)
result=dict(status='candidate upright release reference, source silhouette and common support only',
            frames=[584,708],local_scale=local_scale,bottom_center_m=res.x[:3].tolist(),
            yaw_about_gravity_rad=float(res.x[3]),metric_transform_from_scaled_mesh=T.tolist(),
            candidate_ious=iou.tolist(),original_ious=baseline_iou.tolist(),z_bounds_m=bounds[2], scale_bounds_m_per_unit=bounds[4])
print(result)
(out/'release_pose_silhouette_fit_scale.json').write_text(json.dumps(result,indent=2)+'\n')
tiles=[]
for (f,i,truth),p,overlap in zip(data,polys,iou):
    im=stage2rgb[i,:,:,::-1].copy()
    red=im.copy()
    red[truth]=(.40*red[truth]+.60*np.array([30,50,220])).astype(np.uint8)
    cv2.polylines(red,[p],True,(70,255,245),2,cv2.LINE_AA)
    cv2.putText(red,f'F{f} | mesh projection IoU {overlap:.3f}',(12,22),0,.6,(255,255,255),2,cv2.LINE_AA)
    tiles.append(red)
cv2.imwrite('release_pose_silhouette_fit_scale.jpg',np.hstack(tiles))
