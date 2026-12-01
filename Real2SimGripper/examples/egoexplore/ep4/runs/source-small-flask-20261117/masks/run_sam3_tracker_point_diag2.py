from pathlib import Path
import os,sys,json,numpy as np,torch,cv2
REPO=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
RUN=REPO/'examples/egoexplore/ep4/runs/source-small-flask-20261117'
FR=RUN/'source_frames/F531-840_sam3_720x368'
OUT=RUN/'masks/sam3_tracker_point_diag2';OUT.mkdir(parents=True,exist_ok=True)
os.environ['LIDRA_SKIP_INIT']='true'
sys.path.insert(0,str(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene'))
os.chdir(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene')
from sam3.model_builder import build_sam3_video_predictor
m=build_sam3_video_predictor(checkpoint_path='./models/SAM3/sam3.pt')
s=m.handle_request({'type':'start_session','resource_path':str(FR)})['session_id']
point=[397/720,226/368]
resp=m.handle_request({'type':'add_prompt','session_id':s,'frame_index':0,
                       'points':[point],'point_labels':[1],'obj_id':0})
seed=resp['outputs']; ids=np.asarray(seed['out_obj_ids']).reshape(-1); mm=np.asarray(seed['out_binary_masks'])
if mm.ndim==4 and mm.shape[1]==1:mm=mm[:,0]
sam3=np.load(RUN/'masks/sam3_box_seed/seed_masks.npz')['out_binary_masks'][0].astype(bool)
seed_info={'ids':ids.tolist(),'mask_shape':list(mm.shape)}
if len(mm):
    mask=mm[0].astype(bool)
    inter=int(np.logical_and(mask,sam3).sum());union=int(np.logical_or(mask,sam3).sum())
    yy,xx=np.where(mask); bbox=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)] if len(xx) else None
    seed_info.update({'seed_area':int(mask.sum()),'seed_bbox':bbox,'seed_iou_with_box_mask':float(inter/union) if union else 0.0})
    frame=cv2.imread(str(FR/'000000.jpg'));over=frame.copy();over[mask]=(0,255,255)
    cv2.imwrite(str(OUT/'tracker_seed_overlay.png'),cv2.addWeighted(over,.42,frame,.58,0))
np.savez_compressed(OUT/'tracker_seed.npz',ids=ids,masks=mm,point_norm=np.asarray(point,dtype=np.float32))
print('TRACKER_SEED',json.dumps(seed_info),flush=True)
rows=[]
for r in m.handle_stream_request({'type':'propagate_in_video','session_id':s,'propagation_direction':'forward'}):
    o=r['outputs']; ids=np.asarray(o['out_obj_ids']).reshape(-1); mm=np.asarray(o['out_binary_masks'])
    rows.append({'frame':int(r['frame_index']),'ids':ids.tolist(),'mask_shape':list(mm.shape),'keys':list(o.keys())})
    print('ROW',json.dumps(rows[-1]),flush=True)
    if len(rows)>=5:break
(OUT/'first5_debug.json').write_text(json.dumps({'seed':seed_info,'rows':rows},indent=2)+'\n')
m.handle_request({'type':'close_session','session_id':s})
del m
import gc;gc.collect();torch.cuda.empty_cache()
