from pathlib import Path
import json

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

run=Path.cwd()
raw=np.load(run/'ras_raw.npz')
frames=raw['source_frames']
w2c=raw['w2c']
ras_R=w2c[:,:3,:3].transpose(0,2,1)
ras_C=-np.einsum('fij,fj->fi',ras_R,w2c[:,:3,3])
ras_points=raw['points']
confidence=raw['confidence']
floor_boxes={302: (760, 800, 1240, 945), 323: (750, 810, 1250, 945), 344: (760, 800, 1240, 945), 364: (760, 800, 1240, 945), 708: (760, 800, 1240, 945), 743: (760, 800, 1240, 945), 777: (760, 800, 1240, 945), 825: (760, 800, 1240, 945), 880: (580, 680, 1120, 945), 1038: (570, 770, 1050, 945)}
floor_normals=[]
floor_medians=[]
floor_noise=[]
for frame,(x0,y0,x1,y1) in floor_boxes.items():
    index=int(np.flatnonzero(frames==frame)[0])
    _,h,w,_=ras_points.shape
    xs=slice(round(x0*w/1920),round(x1*w/1920),2)
    ys=slice(round(y0*h/970),round(y1*h/970),2)
    pts=ras_points[index,ys,xs].reshape(-1,3)
    conf=confidence[index,ys,xs].ravel()
    pts=pts[np.isfinite(pts).all(1)&(conf>=np.median(conf))]
    for _ in range(3):
        center=np.median(pts,axis=0)
        _,_,v=np.linalg.svd(pts-center,full_matrices=False)
        normal=v[-1]
        err=np.abs((pts-center)@normal)
        pts=pts[err<=np.quantile(err,.8)]
    normal*=np.sign((ras_C[index]-center)@normal)
    floor_normals.append(normal)
    floor_medians.append(center)
    floor_noise.append(float(np.quantile(err,.95)))
floor_normals=np.array(floor_normals)
floor_medians=np.array(floor_medians)
up=floor_normals[:8].mean(axis=0)
up/=np.linalg.norm(up)
z=np.array([0.,0.,1.])
upright=Rotation.align_vectors(z[None],up[None])[0].as_matrix()

ef=Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven')
ef_c2w=np.load(ef/'camera/traj_c2w.npy')[frames]
ef_sim=np.load(ef/'gravity_align.npz')['M_sim']
ef_R=ef_sim @ ef_c2w[:,:3,:3]
ef_C=ef_c2w[:,:3,3] @ ef_sim.T
mocap=np.load('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/smplx/smplx_episode.npz')
ids=mocap['video_frame_index']
rows=np.array([min(range(len(ids)),key=lambda j:(abs(int(ids[j])-int(f)),abs(float(mocap['video_time_offset_s'][j])))) for f in frames])
sim=np.array([[1,0,0],[0,0,-1],[0,1,0.]])
origin=np.array([0.,0.,-float(mocap['ground_y_m'])])
m_C=mocap['tracker_position'][rows,0].astype(float) @ sim.T + origin
m_R=sim @ mocap['tracker_rotation'][rows,0].astype(float)
attach_R=mocap['attachment_rotation'][0]
attach_t=mocap['attachment_position'][0]
m_attachment_C=m_C+np.einsum('fij,j->fi',m_R,attach_t)
m_attachment_R=m_R @ attach_R
train=np.flatnonzero(np.arange(len(frames))%3!=1)
held=np.flatnonzero(np.arange(len(frames))%3==1)
interaction=np.flatnonzero((frames>=303)&(frames<=621))

def free_similarity(a,b):
    a0,b0=a.mean(0),b.mean(0)
    A,B=a-a0,b-b0
    u,s,v=np.linalg.svd(B.T@A)
    sign=np.diag([1.,1.,np.linalg.det(u@v)])
    R=u@sign@v
    scale=np.trace(np.diag(s)@sign)/np.square(A).sum()
    return scale,R,b0-scale*R@a0

def measure(C,R_cam,scale,rotation,translation):
    e=np.linalg.norm(scale*(ras_C@rotation.T)+translation-C,axis=1)
    rot=[]
    for label,flip in [('identity',np.eye(3)),('flip_yz',np.diag([1,-1,-1]))]:
        pred=rotation@ras_R@flip
        angle=np.degrees(Rotation.from_matrix(R_cam.transpose(0,2,1)@pred).magnitude())
        rot.append((float(np.median(angle[interaction])),label,float(np.quantile(angle[interaction],.95))))
    median_deg,camera_axes,p95_deg=min(rot)
    return dict(scale=float(scale),rotation=rotation.tolist(),translation=translation.tolist(),
        held_p95_mm=float(1000*np.quantile(e[held],.95)),
        interaction_p95_mm=float(1000*np.quantile(e[interaction],.95)),
        interaction_median_mm=float(1000*np.median(e[interaction])),
        interaction_orientation_median_deg=median_deg,interaction_orientation_p95_deg=p95_deg,camera_axis_choice=camera_axes,
        floor_up_error_deg=float(np.degrees(np.arccos(np.clip((rotation@up)[2],-1.,1.)))),
        floor_z_m=(scale*(floor_medians@rotation.T)+translation)[:,2].tolist())

results={}
for label,C,R_cam in [('ef3r',ef_C,ef_R),('mocap_raw',m_C,m_R),('mocap_attachment',m_attachment_C,m_attachment_R)]:
    s,R,t=free_similarity(ras_C[train],C[train])
    def project(x):
        ry=Rotation.from_rotvec(z*x[0]).as_matrix()@upright
        return np.exp(x[1]),ry,x[2:]
    def residual(x):
        sr,rr,tr=project(x)
        return (sr*(ras_C[train]@rr.T)+tr-C[train]).ravel()
    prior_yaw=Rotation.from_matrix(R@upright.T).as_euler('zyx')[0]
    guess=np.r_[prior_yaw,np.log(s),t]
    opt=least_squares(residual,guess,loss='soft_l1',f_scale=.03)
    results[label]={'free':measure(C,R_cam,s,R,t),'gravity_locked':measure(C,R_cam,*project(opt.x))}

payload=dict(source_frames=frames.tolist(),train_frames=frames[train].tolist(),held_frames=frames[held].tolist(),
             floor_source_frames=list(floor_boxes),floor_boxes=list(floor_boxes.values()),mocap_rows=rows.tolist(),
             maximum_mocap_frame_mismatch=int(np.max(np.abs(ids[rows]-frames))),
             floor_up_ras=up.tolist(),floor_normal_error_deg=np.degrees(np.arccos(np.clip(floor_normals@up,-1,1))).tolist(),
             floor_plane_noise_native_units=floor_noise,results=results,
             status='geometry/camera audit only; does not certify flask/rack/counter contact registration')
(run/'registration_camera_audit.json').write_text(json.dumps(payload,indent=2)+'\n')
for label,result in results.items():
    for mode,row in result.items():
        print(label,mode,{k:round(row[k],3) for k in ('scale','held_p95_mm','interaction_p95_mm','interaction_orientation_p95_deg','floor_up_error_deg')})
