from pathlib import Path
import cv2,numpy as np,trimesh,json
R=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/source-small-flask-20261117')
cam=np.load(R/'camera/dense/camera_poses_ras.npz');cframes=cam['source_frames'].astype(int);w2cs=cam['w2c'];K=cam['intrinsic'];scale=float(np.load(R/'asset/registered/placed_asset.npz')['ras_units_per_meter'])
T0=np.load(R/'asset/registered/placed_asset.npz')['T_world_flask']
wrist=np.load(R/'tracking/source_right_wrist_ras_metric.npz');wframes=wrist['source_frames'].astype(int)
Tpad=wrist['T_world_pad_retarget'];valid=wrist['valid'];filled=wrist['filled']
mesh=trimesh.load(R/'asset/registered/small_flask_textured_metric.glb',force='mesh');v=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces)
track=np.load(R/'masks/sam3_tracker_point_track/small_flask_point_track.npz')
out=R/'tracking/pad_attached_pose_audit';out.mkdir(parents=True,exist_ok=True)
FR=R/'source_frames/F531-840_sam3_720x368'
test=[545,552,556,559,573,585,599,621,699,777,783,797,804]
anchors=[545,552,555,556,557,559]
def raster(Tobj,f):
 ci=np.searchsorted(cframes,f);wi=np.searchsorted(wframes,f)
 if ci>=len(cframes) or cframes[ci]!=f or wi>=len(wframes) or wframes[wi]!=f:return None
 w2c=w2cs[ci].copy();w2c[:3,3]/=scale
 world=v@Tobj[:3,:3].T+Tobj[:3,3]
 camera=world@w2c[:3,:3].T+w2c[:3,3]
 if not np.isfinite(camera).all() or np.any(camera[:,2]<=0):return None
 q=camera@K.T;uv=np.rint(q[:,:2]/q[:,2:3]).astype(np.int32)
 ras=np.zeros((368,720),np.uint8)
 for tri in uv[faces]:cv2.fillConvexPoly(ras,tri,1)
 return ras.astype(bool)
rows=[]
for a in anchors:
 ai=np.searchsorted(wframes,a);Ta=Tpad[ai]
 if not valid[ai]:continue
 for f in test:
  fi=np.searchsorted(wframes,f)
  if not valid[fi] or not track['observed'][f-531]:continue
  if f<a:
   To=T0
  else:
   To=Tpad[fi]@np.linalg.inv(Ta)@T0
  pred=raster(To,f)
  if pred is None:continue
  expected=track['masks'][f-531].astype(bool)
  inter=int((pred&expected).sum());union=int((pred|expected).sum())
  iou=inter/union if union else 0.
  rows.append({'anchor_frame':a,'source_frame':f,'pose_iou':float(iou),'predicted_pixels':int(pred.sum()),'mask_pixels':int(expected.sum()),'hand_filled':bool(filled[fi])})
summary=[]
for a in anchors:
 vals=[x['pose_iou'] for x in rows if x['anchor_frame']==a and x['source_frame']>=573 and x['source_frame']<=783]
 summary.append({'anchor_frame':a,'valid_held_frames':len(vals),'mean_iou_573_783':float(np.mean(vals)) if vals else None,'median_iou_573_783':float(np.median(vals)) if vals else None,'per_frame':{str(x['source_frame']):round(x['pose_iou'],3) for x in rows if x['anchor_frame']==a}})
report={'scope':'Single rigid object-to-pad relation anchored to grounded F530 object pose at candidate source contact frame, evaluated by projected SAM3 point-tracker masks; does not optimize scale or pose.','ras_units_per_meter':scale,'anchors':summary,'rows':rows}
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'anchors':summary},indent=2))
