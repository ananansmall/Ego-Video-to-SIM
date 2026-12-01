from pathlib import Path
import json,cv2,numpy as np,trimesh
R=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/source-small-flask-20261117')
cam=np.load(R/'camera/dense/camera_poses_ras.npz')
frames=cam['source_frames'].astype(int);w2cs=cam['w2c'];K=cam['intrinsic'];scale=float(np.load(R/'asset/registered/placed_asset.npz')['ras_units_per_meter'])
T=np.load(R/'asset/registered/placed_asset.npz')['T_world_flask']
mesh=trimesh.load(R/'asset/registered/small_flask_textured_metric.glb',force='mesh')
v=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces)
track=np.load(R/'masks/sam3_tracker_point_track/small_flask_point_track.npz')
seed=np.load(R/'masks/sam3_box_seed/seed_masks.npz')['out_binary_masks'][0].astype(bool)
source=R/'source_frames/F531-840_sam3_720x368'
out=R/'tracking/stationary_pose_audit';out.mkdir(parents=True,exist_ok=True)
targets=[530,531,542,552,573,621,699,777,804,810,824,825,840]
rows=[]
for f in targets:
 ix=np.flatnonzero(frames==f)
 if not len(ix): rows.append({'source_frame':f,'valid_camera':False});continue
 w2c=w2cs[ix[0]].copy();w2c[:3,3]/=scale
 world=v@T[:3,:3].T+T[:3,3]
 camera=world@w2c[:3,:3].T+w2c[:3,3]
 if not np.isfinite(camera).all() or np.any(camera[:,2]<=0):
  rows.append({'source_frame':f,'valid_camera':True,'all_vertices_in_front':False});continue
 uv0=camera@K.T;uv=np.rint(uv0[:,:2]/uv0[:,2:3]).astype(np.int32)
 raster=np.zeros((368,720),np.uint8)
 for tri in uv[faces]:
  cv2.fillConvexPoly(raster,tri,1)
 pred=raster.astype(bool)
 if f<531: expected=seed if f==530 else np.zeros_like(seed)
 else:
  i=f-531
  expected=track['masks'][i].astype(bool) if track['observed'][i] else np.zeros_like(seed)
 inter=int(np.logical_and(pred,expected).sum());union=int(np.logical_or(pred,expected).sum())
 iou=inter/union if union else 0.
 row={'source_frame':f,'valid_camera':True,'all_vertices_in_front':True,'silhouette_iou_stationary_pose':float(iou),
      'expected_px':int(expected.sum()),'projected_px':int(pred.sum()),'intersection_px':inter,
      'camera_center_m':(-w2c[:3,:3].T@w2c[:3,3]).tolist()}
 rows.append(row)
 cap=cv2.imread(str(source/f'{f-531:06d}.jpg')) if 531<=f<=840 else cv2.imread(str(source/'000000.jpg'))
 if cap is not None:
  overlay=cap.copy()
  cv2.drawContours(overlay,cv2.findContours(expected.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(0,255,0),1)
  cv2.drawContours(overlay,cv2.findContours(pred.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(255,100,0),1)
  cv2.rectangle(overlay,(0,0),(360,23),(0,0,0),-1)
  cv2.putText(overlay,f'F{f}: stationary asset vs tracker, IoU={iou:.3f}',(4,17),0,.45,(255,255,255),1,cv2.LINE_AA)
  cv2.imwrite(str(out/f'F{f}.jpg'),np.hstack([cap,overlay]))
meta={'ras_units_per_meter':scale,'T_world_flask':T.tolist(),'mesh_vertices':len(v),'mesh_faces':len(faces),
      'camera_sources':'camera/dense/camera_poses_ras.npz','mask_source':'masks/sam3_tracker_point_track/small_flask_point_track.npz',
      'scope':'Pose hypothesis only: compare one grounded F530 object transform with SAM3 tracker silhouettes; no trajectory fit.'}
(out/'stationary_pose_audit.json').write_text(json.dumps({'metadata':meta,'frames':rows},indent=2)+'\n')
print(json.dumps({'frames':rows,'mesh_vertices':len(v),'faces':len(faces)},indent=2))
