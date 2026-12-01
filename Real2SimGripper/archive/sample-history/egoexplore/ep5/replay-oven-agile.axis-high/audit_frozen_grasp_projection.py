
from pathlib import Path
import cv2,json
import numpy as np
import trimesh
from scipy.spatial import cKDTree

base=Path('examples/egoexplore/ep5')
out=base/'replay-oven-agile.axis-high'
reg_dir=base/'registration-keyframes.ruwkkg2l'
raw=np.load(reg_dir/'ras_raw.npz')
v2=base/'replay-next.e5kCas'
p=np.load(v2/'refined/paired_targets.npz')
r=json.loads((reg_dir/'camera_mount_local_floor_1.json').read_text())
s=json.loads((v2/'scene_assets/scene_audit.json').read_text())
ef=np.load('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven/hands/joint_xyz_cam.npy')
R=np.asarray(r['rotation']); t=np.asarray(r['translation']); scale=r['scale']; shift=np.r_[s['world_shift_xy'],0.]
v=trimesh.load(v2/'refined/case_metric.obj',force='mesh',process=False).vertices
K=raw['K_mean']
pan=[];rows=[]
for f in (418,430,440,447,450,455):
 i=int(np.flatnonzero(raw['source_frames']==f)[0]); j=int(np.flatnonzero(p['src_frames']==f)[0])
 ext=raw['w2c'][i]; C=-ext[:3,:3].T@ext[:3,3]
 camera_p=scale*R@C+t+shift
 camera_R=R@ext[:3,:3].T
 object_pose=p['T_world_object'][j]
 pad_pose=p['T_world_pad'][j]
 model_world=v@object_pose[:3,:3].T+object_pose[:3,3]
 model_cam=(model_world-camera_p)@camera_R
 pad_cam=(pad_pose[:3,3]-camera_p)@camera_R
 hand_cam=ef[f,1,[0,4,8]]
 assert np.all(model_cam[:,2]>0)
 def uv(x):
  q=x@K.T
  return q[...,:2]/q[...,2,None]
 hull=np.rint(cv2.convexHull(uv(model_cam).astype(np.float32))).astype(np.int32)
 im=raw['rgb'][i,:,:,::-1].copy()
 cv2.polylines(im,[hull],True,(45,210,255),2)
 for k,pt in enumerate(np.rint(uv(hand_cam)).astype(int)):
  cv2.circle(im,tuple(pt),5,[(200,200,200),(230,100,255),(120,250,100)][k],-1)
 pad_px=np.rint(uv(pad_cam)).astype(int);cv2.drawMarker(im,tuple(pad_px),(20,80,255),cv2.MARKER_CROSS,15,2)
 cv2.putText(im,f'F{f}   V2 mesh and pad / EF3R right tips', (12,26),0,.65,(255,255,255),2)
 pan.append(im)
 dist=cKDTree(model_cam).query(hand_cam)[0]*1000
 rows.append({'frame':f,'wrist_thumb_index_to_v2_mesh_vertex_mm':dist.tolist(),'v2_pad_uv':uv(pad_cam).tolist(),'right_wrist_thumb_index_uv':uv(hand_cam).tolist()})
cv2.imwrite(str(out/'frozen_grasp_source_backprojection.jpg'),np.vstack([np.hstack(pan[i:i+3]) for i in (0,3)]))
(out/'frozen_grasp_source_backprojection.json').write_text(json.dumps({'scope':'Reprojects the frozen V2 pose assumption into source camera. Draws the modeled flask hull (yellow), frozen pad center (red), estimated right wrist (gray), thumb (magenta), index (green). No direct measurement of human contact.', 'rows':rows},indent=2)+'\n')
print([(r['frame'],r['wrist_thumb_index_to_v2_mesh_vertex_mm'][1:]) for r in rows])
