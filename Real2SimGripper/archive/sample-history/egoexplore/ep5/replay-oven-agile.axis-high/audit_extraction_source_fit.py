
from pathlib import Path
import json,cv2,numpy as np,trimesh
from scipy.spatial import cKDTree
b=Path('examples/egoexplore/ep5')
out=b/'replay-oven-agile.axis-high'
r=b/'registration-keyframes.ruwkkg2l/full_ras_audit'
a=np.load(r/'ras_raw.npz')
reg=json.loads((r/'camera_mount_local_floor_1.json').read_text())
fits=json.loads((r/'visible_flask_pose_track_fits_fast.json').read_text())['fits']
R=np.array(reg['rotation']);t=np.array(reg['translation']);s=reg['scale']
v=trimesh.load(b/'replay-oven-agile.stageb-high/release_anchor/seq/object_pose/scaled_mesh.obj',force='mesh',process=False).vertices
j=np.load('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven/hands/joint_xyz_cam.npy')
K=a['K_mean']; panels=[]; rows=[]
for f in (460,467):
 i=int(np.flatnonzero(a['source_frames']==f)[0]);E=a['w2c'][i]
 c=-E[:3,:3].T@E[:3,3]
 rw=R@E[:3,:3].T;cw=s*R@c+t
 T=np.asarray(fits[str(f)]['T_metric_from_scaled_local'])
 vcam=(v@T[:3,:3].T+T[:3,3]-cw)@rw
 hand=j[f,1,[0,4,8]]
 def project(p):
  z=p@K.T
  return z[:,:2]/z[:,2,None]
 im=a['rgb'][i,:,:,::-1].copy()
 pts=np.rint(project(hand)).astype(int)
 cv2.polylines(im,[np.rint(cv2.convexHull(project(vcam).astype(np.float32))).astype(np.int32)],True,(35,220,255),2)
 for pt,color in zip(pts,[(220,220,220),(245,90,255),(90,240,110)]):cv2.circle(im,tuple(pt),5,color,-1)
 cv2.putText(im,f'F{f} same-frame bottle candidate and right hand', (15,26),0,.64,(255,255,255),2)
 dist,ix=cKDTree(vcam).query(hand)
 local_tip=(hand@rw.T+cw-T[:3,3])@T[:3,:3]
 rows.append(dict(source_frame=f,mask_iou=fits[str(f)]['silhouette_hull_iou'],
                  wrist_thumb_index_nearest_vertex_mm=(dist*1000).tolist(),
                  thumb_index_flask_local_xyz_m=local_tip[1:].tolist(),
                  nearest_vertex_flask_local_xyz_m=v[ix].tolist()))
 panels.append(im)
assert cv2.imwrite(str(out/'extraction_F460_F467_source_fit.jpg'),np.hstack(panels))
(out/'extraction_F460_F467_source_fit.json').write_text(json.dumps({'scope':'Existing fixed-scale partial-mask fit with matching source camera, hand XYZ and no V2 spawn hypothesis. Nearest vertices are unsigned evidence only.', 'rows':rows},indent=2)+'\n')
print([(x['source_frame'],x['wrist_thumb_index_nearest_vertex_mm']) for x in rows])
