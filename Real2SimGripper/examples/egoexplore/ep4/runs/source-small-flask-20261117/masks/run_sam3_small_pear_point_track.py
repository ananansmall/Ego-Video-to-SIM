from pathlib import Path
import os,sys,json,numpy as np,torch,cv2
REPO=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
RUN=REPO/'examples/egoexplore/ep4/runs/source-small-flask-20261117'
FRAME_DIR=RUN/'source_frames/F531-840_sam3_720x368'
OUT=RUN/'masks/sam3_tracker_point_track';OUT.mkdir(parents=True,exist_ok=True)
START,STOP,H,W=531,840,368,720
os.environ['LIDRA_SKIP_INIT']='true'
sys.path.insert(0,str(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene'))
os.chdir(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene')
from sam3.model_builder import build_sam3_video_predictor
model=build_sam3_video_predictor(checkpoint_path='./models/SAM3/sam3.pt')
session=model.handle_request({'type':'start_session','resource_path':str(FRAME_DIR)})['session_id']
# Official SAM3 tracker point API: normalized positive point inside the source-reviewed pear flask.
point=[397/W,226/H]
target_id=0
seed=model.handle_request({'type':'add_prompt','session_id':session,'frame_index':0,
                           'points':[point],'point_labels':[1],'obj_id':target_id})['outputs']
seed_ids=np.asarray(seed['out_obj_ids']).reshape(-1)
seed_masks=np.asarray(seed['out_binary_masks'])
if seed_masks.ndim==4 and seed_masks.shape[1]==1:seed_masks=seed_masks[:,0]
if target_id not in seed_ids: raise RuntimeError(f'tracker seed omitted object {target_id}; ids={seed_ids.tolist()}')
seed_mask=seed_masks[int(np.flatnonzero(seed_ids==target_id)[0])].astype(bool)
box_mask=np.load(RUN/'masks/sam3_box_seed/seed_masks.npz')['out_binary_masks'][0].astype(bool)
inter=int(np.logical_and(seed_mask,box_mask).sum());union=int(np.logical_or(seed_mask,box_mask).sum())
seed_iou=float(inter/union) if union else 0.0
N=STOP-START+1
masks=np.zeros((N,H,W),dtype=np.uint8);observed=np.zeros(N,dtype=bool)
scores=np.full(N,np.nan,dtype=np.float32);areas=np.zeros(N,dtype=np.int32)
boxes=np.full((N,4),-1,dtype=np.int32);response_ids=[[] for _ in range(N)]
for response in model.handle_stream_request({'type':'propagate_in_video','session_id':session,
                                              'propagation_direction':'forward'}):
    fi=int(response['frame_index']);outputs=response['outputs']
    if outputs is None:continue
    ids=np.asarray(outputs['out_obj_ids']).reshape(-1);response_ids[fi]=ids.astype(int).tolist()
    mm=np.asarray(outputs['out_binary_masks'])
    if mm.ndim==4 and mm.shape[1]==1:mm=mm[:,0]
    probs=np.asarray(outputs.get('out_probs',np.full(len(ids),np.nan))).reshape(-1)
    where=np.flatnonzero(ids==target_id)
    if len(where)==0:continue
    j=int(where[0]);mask=np.asarray(mm[j]).astype(bool)
    if mask.shape!=(H,W):raise RuntimeError(f'frame {fi}: bad mask shape {mask.shape}')
    masks[fi]=mask;observed[fi]=True;areas[fi]=int(mask.sum())
    if j<len(probs):scores[fi]=float(probs[j])
    yy,xx=np.where(mask)
    if len(xx):boxes[fi]=[xx.min(),yy.min(),xx.max()+1,yy.max()+1]
np.savez_compressed(OUT/'small_flask_point_track.npz',
                    source_frame=np.arange(START,STOP+1,dtype=np.int32),
                    frame_index=np.arange(N,dtype=np.int32),
                    object_id=np.full(N,target_id,dtype=np.int32),observed=observed,
                    masks=masks,mask_area_px=areas,bbox_xyxy=boxes,score=scores,
                    response_obj_ids=np.asarray([json.dumps(x) for x in response_ids]),
                    point_norm=np.asarray(point,dtype=np.float32),seed_iou_box_mask=np.asarray(seed_iou,dtype=np.float32))
rows=[]
for i in range(N):
    rows.append({'frame_index':i,'source_frame':START+i,'observed':bool(observed[i]),
                 'mask_area_px':int(areas[i]) if observed[i] else None,
                 'bbox_xyxy':boxes[i].tolist() if observed[i] else None,
                 'score':float(scores[i]) if np.isfinite(scores[i]) else None,
                 'response_obj_ids':response_ids[i]})
summary={'source_video':'/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4',
         'window':[START,STOP],'grid_hw':[H,W],'model':'SAM3 official video predictor Tracker point API',
         'checkpoint':'./models/SAM3/sam3.pt','positive_point_xy_norm':point,'point_label':1,
         'object_id':target_id,'frame_count':N,'observed_frames':int(observed.sum()),
         'coverage_fraction':float(observed.mean()),
         'box_prompt_seed_mask_iou':seed_iou,
         'area_quantiles_px':np.quantile(areas[observed],[0,.1,.5,.9,1]).tolist() if observed.any() else [],
         'per_frame':rows,'npz':'small_flask_point_track.npz',
         'npz_schema':{'source_frame':'(N,) exact decoded file-003 row','frame_index':'(N,) zero-based crop row',
                       'object_id':'(N,) ID 0','observed':'(N,) bool; false means no observation',
                       'masks':'(N,H,W) uint8 0/1','mask_area_px':'(N,)','bbox_xyxy':'(N,4), -1 if missing',
                       'score':'(N,) float32 (NaN if unavailable)','response_obj_ids':'(N,) JSON ID lists',
                       'point_norm':'(2,) normalized positive seed point','seed_iou_box_mask':'scalar IoU at F531'}}
(OUT/'track_metadata.json').write_text(json.dumps(summary,indent=2)+'\n')
writer=cv2.VideoWriter(str(OUT/'small_flask_point_track_preview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),15.0,(W,H))
for i in range(N):
    frame=cv2.imread(str(FRAME_DIR/f'{i:06d}.jpg'))
    if observed[i]:
        mask=masks[i].astype(bool);over=frame.copy();over[mask]=(0,255,255)
        frame=cv2.addWeighted(over,.40,frame,.60,0)
        x0,y0,x1,y1=boxes[i];cv2.rectangle(frame,(x0,y0),(x1,y1),(255,255,255),1)
        label=f'F{START+i} obj={target_id} area={areas[i]}'
    else:label=f'F{START+i} NO OBSERVATION'
    cv2.putText(frame,label,(8,H-9),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    writer.write(frame)
writer.release()
model.handle_request({'type':'close_session','session_id':session})
del model
import gc;gc.collect();torch.cuda.empty_cache()
print(json.dumps({k:v for k,v in summary.items() if k!='per_frame'},indent=2),flush=True)
