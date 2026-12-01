from pathlib import Path
import os, sys, json, numpy as np, cv2, torch
REPO=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
RUN=REPO/'examples/egoexplore/ep4/runs/source-small-flask-20261117'
FRAME_DIR=RUN/'source_frames/F531-840_sam3_720x368'
OUT=RUN/'masks/sam3_box_track'
OUT.mkdir(parents=True,exist_ok=True)
START,STOP,H,W=531,840,368,720
os.environ['LIDRA_SKIP_INIT']='true'
sys.path.insert(0,str(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene'))
os.chdir(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene')
from sam3.model_builder import build_sam3_video_predictor
model=build_sam3_video_predictor(checkpoint_path='./models/SAM3/sam3.pt')
session=model.handle_request({'type':'start_session','resource_path':str(FRAME_DIR)})['session_id']
box_xywh=[374/W,190/H,46/W,62/H]
seed=model.handle_request({'type':'add_prompt','session_id':session,'frame_index':0,
                           'text':'small yellow flask','bounding_boxes':[box_xywh],
                           'bounding_box_labels':[1]})['outputs']
seed_ids=np.asarray(seed['out_obj_ids'])
if len(seed_ids)!=1: raise RuntimeError(f'expected 1 positive-seed object, got {seed_ids}')
target_id=int(seed_ids[0])
N=STOP-START+1
masks=np.zeros((N,H,W),dtype=np.uint8)
observed=np.zeros(N,dtype=bool)
scores=np.full(N,np.nan,dtype=np.float32)
areas=np.zeros(N,dtype=np.int32)
boxes=np.full((N,4),-1,dtype=np.int32)
for response in model.handle_stream_request({'type':'propagate_in_video','session_id':session,
                                              'propagation_direction':'forward'}):
    fi=int(response['frame_index'])
    outputs=response['outputs']
    ids=np.asarray(outputs['out_obj_ids']).reshape(-1)
    mm=np.asarray(outputs['out_binary_masks'])
    if mm.ndim==4 and mm.shape[1]==1: mm=mm[:,0]
    prob=np.asarray(outputs.get('out_probs',np.full(len(ids),np.nan))).reshape(-1)
    where=np.flatnonzero(ids==target_id)
    if len(where)==0: continue
    j=int(where[0])
    m=np.asarray(mm[j]).astype(bool)
    if m.shape!=(H,W): raise RuntimeError(f'frame {fi}: unexpected mask shape {m.shape}')
    masks[fi]=m
    observed[fi]=True
    areas[fi]=int(m.sum())
    if j<len(prob): scores[fi]=float(prob[j])
    yy,xx=np.where(m)
    if len(xx): boxes[fi]=[xx.min(),yy.min(),xx.max()+1,yy.max()+1]
np.savez_compressed(OUT/'small_flask_track.npz',source_frame=np.arange(START,STOP+1,dtype=np.int32),
                    frame_index=np.arange(N,dtype=np.int32),object_id=np.full(N,target_id,dtype=np.int32),
                    observed=observed,masks=masks,mask_area_px=areas,bbox_xyxy=boxes,score=scores,
                    seed_box_xywh_norm=np.asarray(box_xywh,dtype=np.float32))
rows=[]
for i in range(N):
    rows.append({'frame_index':i,'source_frame':START+i,'observed':bool(observed[i]),
                 'mask_area_px':int(areas[i]) if observed[i] else None,
                 'bbox_xyxy':boxes[i].tolist() if observed[i] else None,
                 'score':float(scores[i]) if np.isfinite(scores[i]) else None})
summary={'source_video':'/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4',
         'window':[START,STOP],'grid_hw':[H,W],'model':'SAM3 official video predictor',
         'checkpoint':'./models/SAM3/sam3.pt','prompt_text':'small yellow flask',
         'positive_box_xywh_norm':box_xywh,'positive_box_label':1,'object_id':target_id,
         'observed_frames':int(observed.sum()),'frame_count':N,
         'area_quantiles_px':np.quantile(areas[observed],[0,.1,.5,.9,1]).tolist() if observed.any() else [],
         'per_frame':rows,'npz':'small_flask_track.npz',
         'npz_schema':{'source_frame':'(N,) exact decoded file-003 row','frame_index':'(N,) 0-based in crop',
                       'observed':'(N,) bool; false means no observation, mask row is placeholder zero',
                       'masks':'(N,H,W) uint8 0/1','mask_area_px':'(N,)','bbox_xyxy':'(N,4), -1 if missing',
                       'score':'(N,) float32, NaN if unavailable'}}
(OUT/'track_metadata.json').write_text(json.dumps(summary,indent=2)+'\n')
writer=cv2.VideoWriter(str(OUT/'small_flask_track_preview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),15.0,(W,H))
for i in range(N):
    frame=cv2.imread(str(FRAME_DIR/f'{i:06d}.jpg'))
    if observed[i]:
        m=masks[i].astype(bool)
        over=frame.copy(); over[m]=(0,255,255)
        frame=cv2.addWeighted(over,.40,frame,.60,0)
        x0,y0,x1,y1=boxes[i]
        cv2.rectangle(frame,(x0,y0),(x1,y1),(255,255,255),1)
        label=f'F{START+i} obj={target_id} area={areas[i]}'
    else: label=f'F{START+i} NO OBSERVATION'
    cv2.putText(frame,label,(8,H-9),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    writer.write(frame)
writer.release()
model.handle_request({'type':'close_session','session_id':session})
del model
import gc;gc.collect();torch.cuda.empty_cache()
print(json.dumps({k:v for k,v in summary.items() if k!='per_frame'},indent=2),flush=True)
