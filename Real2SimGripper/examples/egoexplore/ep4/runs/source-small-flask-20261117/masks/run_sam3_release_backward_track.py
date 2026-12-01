from pathlib import Path
import os,sys,json,numpy as np,torch,cv2
REPO=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
RUN=REPO/'examples/egoexplore/ep4/runs/source-small-flask-20261117'
FRAME_DIR=RUN/'source_frames/F531-840_sam3_720x368'
OUT=RUN/'masks/sam3_tracker_release_backward';OUT.mkdir(parents=True,exist_ok=True)
START,STOP,H,W=531,840,368,720
seed_frame=825;seed_idx=seed_frame-START
release=np.load(RUN/'tracking/release_seed/release_mask.npz')
seed_mask=release['mask'].astype(bool)
yy,xx=np.where(seed_mask)
if len(xx)<500:raise RuntimeError('reviewed release seed mask is unexpectedly small')
point=[float(np.mean(xx)/W),float(np.mean(yy)/H)]
os.environ['LIDRA_SKIP_INIT']='true'
sys.path.insert(0,str(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene'))
os.chdir(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene')
from sam3.model_builder import build_sam3_video_predictor
model=build_sam3_video_predictor(checkpoint_path='./models/SAM3/sam3.pt')
session=model.handle_request({'type':'start_session','resource_path':str(FRAME_DIR)})['session_id']
seed=model.handle_request({'type':'add_prompt','session_id':session,'frame_index':seed_idx,
                           'points':[point],'point_labels':[1],'obj_id':0})['outputs']
ids=np.asarray(seed['out_obj_ids']).reshape(-1);sm=np.asarray(seed['out_binary_masks'])
if sm.ndim==4 and sm.shape[1]==1:sm=sm[:,0]
where=np.flatnonzero(ids==0)
if not len(where):raise RuntimeError(f'release seed prompt did not create object 0: {ids.tolist()}')
seed_pred=sm[int(where[0])].astype(bool)
inter=int((seed_pred&seed_mask).sum());union=int((seed_pred|seed_mask).sum());seed_iou=inter/union if union else 0.
N=STOP-START+1;masks=np.zeros((N,H,W),np.uint8);observed=np.zeros(N,bool);areas=np.zeros(N,np.int32);boxes=np.full((N,4),-1,np.int32);scores=np.full(N,np.nan,np.float32)
for r in model.handle_stream_request({'type':'propagate_in_video','session_id':session,
                                      'propagation_direction':'backward','start_frame_index':seed_idx}):
 fi=int(r['frame_index']);o=r['outputs']
 if o is None:continue
 out_ids=np.asarray(o['out_obj_ids']).reshape(-1);mm=np.asarray(o['out_binary_masks'])
 if mm.ndim==4 and mm.shape[1]==1:mm=mm[:,0]
 p=np.asarray(o.get('out_probs',np.full(len(out_ids),np.nan))).reshape(-1)
 ix=np.flatnonzero(out_ids==0)
 if not len(ix):continue
 j=int(ix[0]);m=mm[j].astype(bool)
 if m.shape!=(H,W):raise RuntimeError(f'bad frame {fi} mask shape {m.shape}')
 masks[fi]=m;observed[fi]=True;areas[fi]=int(m.sum())
 if j<len(p):scores[fi]=float(p[j])
 y,x=np.where(m)
 if len(x):boxes[fi]=[x.min(),y.min(),x.max()+1,y.max()+1]
np.savez_compressed(OUT/'small_flask_release_backward.npz',source_frame=np.arange(START,STOP+1,dtype=np.int32),
 frame_index=np.arange(N,dtype=np.int32),object_id=np.zeros(N,np.int32),observed=observed,masks=masks,
 mask_area_px=areas,bbox_xyxy=boxes,score=scores,seed_source_frame=np.asarray(seed_frame,np.int32),
 seed_point_norm=np.asarray(point,np.float32),seed_mask_iou=np.asarray(seed_iou,np.float32))
summary={'source_video':'/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4',
 'source_window':[START,STOP],'direction':'backward','seed_source_frame':seed_frame,'seed_frame_index':seed_idx,
 'seed_point_normalized':point,'seed_tracker_mask_iou_with_reviewed_release_mask':float(seed_iou),
 'seed_mask_pixels':int(seed_mask.sum()),'observed_frames':int(observed.sum()),'frame_count':N,
 'observed_source_spans':[], 'mask_file':'small_flask_release_backward.npz'}
spans=[];a=None;prev=None
for i in range(N):
 if observed[i] and a is None:a=START+i
 if a is not None and not observed[i]:spans.append([a,prev]);a=None
 if observed[i]:prev=START+i
if a is not None:spans.append([a,prev])
summary['observed_source_spans']=spans
(OUT/'track_metadata.json').write_text(json.dumps(summary,indent=2)+'\n')
writer=cv2.VideoWriter(str(OUT/'small_flask_release_backward_preview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),15,(W,H))
for i in range(N):
 im=cv2.imread(str(FRAME_DIR/f'{i:06d}.jpg'))
 if observed[i]:
  m=masks[i].astype(bool);over=im.copy();over[m]=(0,255,255);im=cv2.addWeighted(over,.4,im,.6,0)
  x0,y0,x1,y1=boxes[i];cv2.rectangle(im,(x0,y0),(x1,y1),(255,255,255),1);label=f'F{START+i} reverse point track area={areas[i]}'
 else:label=f'F{START+i} NO OBSERVATION'
 cv2.putText(im,label,(8,H-9),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1,cv2.LINE_AA);writer.write(im)
writer.release()
model.handle_request({'type':'close_session','session_id':session})
del model
import gc;gc.collect();torch.cuda.empty_cache()
print(json.dumps(summary,indent=2),flush=True)
