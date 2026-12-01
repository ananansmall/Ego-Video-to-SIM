from pathlib import Path
import os, sys, json, numpy as np, cv2, torch
REPO=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
RUN=REPO/'examples/egoexplore/ep4/runs/source-small-flask-20261117'
FRAME_DIR=RUN/'source_frames/F531-840_sam3_720x368'
OUT=RUN/'masks/sam3_box_seed'
OUT.mkdir(parents=True, exist_ok=True)
H,W=368,720
os.environ['LIDRA_SKIP_INIT']='true'
sys.path.insert(0,str(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene'))
os.chdir(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene')
from sam3.model_builder import build_sam3_video_predictor
model=build_sam3_video_predictor(checkpoint_path='./models/SAM3/sam3.pt')
session=model.handle_request({'type':'start_session','resource_path':str(FRAME_DIR)})['session_id']
box_xywh=[374/W,190/H,46/W,62/H]
resp=model.handle_request({'type':'add_prompt','session_id':session,'frame_index':0,
                           'text':'small yellow flask','bounding_boxes':[box_xywh],
                           'bounding_box_labels':[1]})
outputs=resp['outputs']
obj_ids=np.asarray(outputs['out_obj_ids'])
masks=np.asarray(outputs['out_binary_masks'])
if masks.ndim==4 and masks.shape[1]==1: masks=masks[:,0]
np.savez_compressed(OUT/'seed_masks.npz',out_obj_ids=obj_ids,out_binary_masks=masks,
                    box_xywh_norm=np.asarray(box_xywh,dtype=np.float32))
frame=cv2.imread(str(FRAME_DIR/'000000.jpg'))
summary=[]
for i,mask in enumerate(masks):
    m=np.asarray(mask).astype(bool)
    yy,xx=np.where(m)
    bbox=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)] if len(xx) else None
    area=int(m.sum())
    summary.append({'index':i,'obj_id':int(obj_ids[i]),'mask_area':area,'bbox_xyxy':bbox})
    overlay=frame.copy()
    overlay[m]=(0,255,255)
    overlay=cv2.addWeighted(overlay,.48,frame,.52,0)
    if bbox: cv2.rectangle(overlay,(bbox[0],bbox[1]),(bbox[2],bbox[3]),(255,255,255),1)
    cv2.putText(overlay,f'F531 obj={int(obj_ids[i])} area={area}',(8,18+18*i),
                cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(str(OUT/f'seed_obj_{i}.png'),overlay)
meta={'source_video':'/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4',
      'source_frame':531,'grid_hw':[H,W],'model':'SAM3 official video predictor','text':'small yellow flask',
      'bounding_box_format':'normalized xywh','bounding_box_positive_label':1,'box_xywh_norm':box_xywh,
      'response_keys':list(outputs.keys()),'objects':summary,'npz_schema':{'out_obj_ids':'(N,)','out_binary_masks':'(N,H,W)','box_xywh_norm':'(4,)'}}
(OUT/'seed_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
model.handle_request({'type':'close_session','session_id':session})
del model
import gc; gc.collect(); torch.cuda.empty_cache()
print(json.dumps(meta,indent=2),flush=True)
