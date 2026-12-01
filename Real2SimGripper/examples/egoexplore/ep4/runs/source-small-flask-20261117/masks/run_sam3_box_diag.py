from pathlib import Path
import os,sys,json,numpy as np,torch
REPO=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
RUN=REPO/'examples/egoexplore/ep4/runs/source-small-flask-20261117'
FR=RUN/'source_frames/F531-840_sam3_720x368'
OUT=RUN/'masks/sam3_box_diag';OUT.mkdir(parents=True,exist_ok=True)
os.environ['LIDRA_SKIP_INIT']='true'
sys.path.insert(0,str(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene'))
os.chdir(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene')
from sam3.model_builder import build_sam3_video_predictor
m=build_sam3_video_predictor(checkpoint_path='./models/SAM3/sam3.pt')
s=m.handle_request({'type':'start_session','resource_path':str(FR)})['session_id']
box=[374/720,190/368,46/720,62/368]
seed=m.handle_request({'type':'add_prompt','session_id':s,'frame_index':0,'text':'small yellow flask','bounding_boxes':[box],'bounding_box_labels':[1]})['outputs']
print('SEED',json.dumps({'ids':np.asarray(seed['out_obj_ids']).tolist(),'mask_shape':np.asarray(seed['out_binary_masks']).shape,'keys':list(seed.keys())}),flush=True)
rows=[]
for r in m.handle_stream_request({'type':'propagate_in_video','session_id':s,'propagation_direction':'forward'}):
    o=r['outputs']; ids=np.asarray(o['out_obj_ids']).reshape(-1)
    mm=np.asarray(o['out_binary_masks'])
    rows.append({'frame':int(r['frame_index']),'ids':ids.tolist(),'mask_shape':list(mm.shape),'keys':list(o.keys())})
    print('ROW',json.dumps(rows[-1]),flush=True)
    if len(rows)>=5: break
(OUT/'first5_debug.json').write_text(json.dumps(rows,indent=2)+'\n')
m.handle_request({'type':'close_session','session_id':s})
del m
import gc;gc.collect();torch.cuda.empty_cache()
