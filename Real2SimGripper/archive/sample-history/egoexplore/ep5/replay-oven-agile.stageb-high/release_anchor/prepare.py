from pathlib import Path
import json, shutil
import cv2
import numpy as np
import trimesh
ep=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5')
root=Path.cwd()/'release_anchor'
dst=root/'seq'
src=ep/'agile-ep5-preflight.BmuXlp/contact_windows/ras_anchors/seq_stage2_mano_left_stage2'
a=ep/'registration-keyframes.ruwkkg2l/full_ras_audit'
base=src.parent/'object_pose_F509_common144'
data=np.load(a/'ras_raw.npz')
ix=int(np.flatnonzero(data['source_frames']==584)[0])
w2c=data['w2c'][ix]
reg=json.loads((a/'camera_mount_local_floor_1.json').read_text())
r=np.array(reg['rotation']); t=np.array(reg['translation']); s=reg['scale']
cw=r@w2c[:3,:3].T
cp=s*r@(-w2c[:3,:3].T@w2c[:3,3])+t
fit=json.loads((a/'release_pose_silhouette_fit_scale.json').read_text())
T=np.array(fit['metric_transform_from_scaled_mesh'])
pose=np.eye(4); pose[:3,:3]=cw.T@T[:3,:3]; pose[:3,3]=cw.T@(T[:3,3]-cp)
assert np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=3e-5)
for sub in ('rgb','moge/depth','moge/valid_mask','mask/hand','mask/object','wilor','hand_processed','object_pose/ob_in_cam'):
 (dst/sub).mkdir(parents=True,exist_ok=True)
for sub in ('rgb','moge/depth','moge/valid_mask','mask/hand','mask/object'):
 shutil.copy2(src/sub/'00001.png',dst/sub/'00000.png')
shutil.copy2(src/'moge/cam_K.txt',dst/'moge/cam_K.txt')
for sub in ('wilor','hand_processed'):
 for f in (src/sub).glob('*.npz'):
  with np.load(f,allow_pickle=True) as z:
   np.savez_compressed(dst/sub/f.name,**{k:(z[k][1:2] if z[k].ndim and z[k].shape[0]==2 else z[k]) for k in z.files})
for f in base.iterdir():
 if f.suffix in ('.obj','.png','.mtl'): shutil.copy2(f,dst/'object_pose'/f.name)
np.savetxt(dst/'object_pose/ob_in_cam/000000.txt',pose)
mesh=trimesh.load(dst/'object_pose/scaled_mesh.obj',force='mesh',process=False)
pts=mesh.vertices@pose[:3,:3].T+pose[:3,3]
K=data['K_mean']; q=pts@K.T
hull=cv2.convexHull((q[:,:2]/q[:,2,None]).astype(np.float32))
mask=cv2.imread(str(dst/'mask/object/00000.png'),0)>0
pix=np.zeros(mask.shape,np.uint8); cv2.fillConvexPoly(pix,np.rint(hull).astype(np.int32),1)
iou=float(np.logical_and(mask,pix).sum()/np.logical_or(mask,pix).sum())
assert iou>.65,(iou,mask.shape)
(root/'source_evidence.json').write_text(json.dumps(dict(frame=584,source_camera_row=ix,release_seed_iou=iou,pose_camera=pose.tolist(),mesh_scale_m_per_unit=fit['local_scale'],scope='F584 left-hand observational optimization; seated flask pose fixed'),indent=2)+'\n')
print('F584 exact input',iou,mask.sum(),flush=True)
