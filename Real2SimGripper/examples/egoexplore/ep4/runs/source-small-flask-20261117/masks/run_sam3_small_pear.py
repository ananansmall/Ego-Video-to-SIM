from pathlib import Path
import os, sys, json, pickle
import cv2, numpy as np, torch

REPO=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
RUN=REPO/'examples/egoexplore/ep4/runs/source-small-flask-20261117'
VIDEO=Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4')
START,STOP=531,840
H,W=368,720
FRAMES=RUN/'source_frames/F531-840_sam3_720x368'
OUT=RUN/'masks/sam3_small_pear_video'
FRAMES.mkdir(parents=True,exist_ok=True)
OUT.mkdir(parents=True,exist_ok=True)

# Decode the exact decoded source rows and resize identically to the RAS point-map grid.
cap=cv2.VideoCapture(str(VIDEO))
if not cap.isOpened(): raise RuntimeError(f'cannot open source video {VIDEO}')
cap.set(cv2.CAP_PROP_POS_FRAMES,START)
frame_map=[]
for source_frame in range(START,STOP+1):
    ok,bgr=cap.read()
    if not ok: raise RuntimeError(f'cannot decode source frame {source_frame}')
    resized=cv2.resize(bgr,(W,H),interpolation=cv2.INTER_LINEAR)
    rel=source_frame-START
    path=FRAMES/f'{rel:06d}.jpg'
    if not cv2.imwrite(str(path),resized,[cv2.IMWRITE_JPEG_QUALITY,98]):
        raise RuntimeError(f'cannot save {path}')
    frame_map.append({'frame_index':rel,'source_frame':source_frame,'file':path.name})
cap.release()
(FRAMES/'source_frame_map.json').write_text(json.dumps({'source_video':str(VIDEO),'window':[START,STOP],'grid_hw':[H,W],'resize':'cv2.INTER_LINEAR','rows':frame_map},indent=2)+'\n')

# One text prompt on the visible seed frame; use the existing EP4 SAM3 video-tracking code.
os.environ['LIDRA_SKIP_INIT']='true'
sys.path.insert(0,str(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene'))
os.chdir(REPO/'examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene')
from sam3.model_builder import build_sam3_video_predictor
from src.object_segmentation import segment_and_track
model=build_sam3_video_predictor(checkpoint_path="./models/SAM3/sam3.pt")
response=model.handle_request(request={'type':'start_session','resource_path':str(FRAMES)})
session=response['session_id']
prompt='small yellow pear-shaped flask'
tracks=segment_and_track(prompt,model,session)
with (OUT/'sam3_tracks_raw.pkl').open('wb') as f: pickle.dump(tracks,f,pickle.HIGHEST_PROTOCOL)

# Describe candidate tracks against the seed-frame color component and a source-visible ROI.
first=cv2.imread(str(FRAMES/'000000.jpg'),cv2.IMREAD_COLOR)
rgb=cv2.cvtColor(first,cv2.COLOR_BGR2RGB)
hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
yellow=((hsv[:,:,0]>=10)&(hsv[:,:,0]<=45)&(hsv[:,:,1]>=70)&(hsv[:,:,2]>=60)).astype(np.uint8)
n,labels,stats,centers=cv2.connectedComponentsWithStats(yellow,8)
# Initial source-visible small pear flask was localized near (397,224) on the 720x368 grid.
roi=(350,170,455,280)
seed=[]
for label in range(1,n):
    x,y,w,h,area=stats[label]
    cx,cy=centers[label]
    if roi[0]<=cx<=roi[2] and roi[1]<=cy<=roi[3] and area>=100:
        seed.append((int(area),int(label),(int(x),int(y),int(x+w),int(y+h)),(float(cx),float(cy))))
seed.sort(reverse=True)
seed_mask=(labels==seed[0][1]) if seed else np.zeros((H,W),bool)

def bbox(mask):
    y,x=np.where(mask)
    if len(x)==0:return None
    return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
def iou_box(a,b):
    if a is None or b is None:return 0.0
    ix=max(0,min(a[2],b[2])-max(a[0],b[0]));iy=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=ix*iy; union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return float(inter/union) if union else 0.0
seed_box=seed[0][2] if seed else None
summary=[]
for ti,track in enumerate(tracks):
    by_frame={int(r['frame_id']):np.asarray(r['mask'],bool) for r in track}
    areas=np.array([m.sum() for m in by_frame.values()],dtype=int)
    seed_entry=by_frame.get(0,np.zeros((H,W),bool))
    denom=max(int(seed_entry.sum()),1)
    overlap=int(np.logical_and(seed_entry,seed_mask).sum())
    ids=sorted(by_frame)
    summary.append({'track_index':ti,'rows':len(ids),'start_replay_frame':ids[0] if ids else None,'end_replay_frame':ids[-1] if ids else None,'start_source_frame':START+ids[0] if ids else None,'end_source_frame':START+ids[-1] if ids else None,'seed_frame_present':0 in by_frame,'seed_area_px':int(seed_entry.sum()),'seed_bbox':bbox(seed_entry),'seed_yellow_overlap':float(overlap/denom),'seed_box_iou':iou_box(bbox(seed_entry),seed_box),'median_area_px':float(np.median(areas)) if len(areas) else 0.0,'p95_area_px':float(np.quantile(areas,.95)) if len(areas) else 0.0,'mask_by_replay_frame':by_frame})

# Keep raw track masks separate; JSON contains only compact metadata.
compact=[{k:v for k,v in t.items() if k!='mask_by_replay_frame'} for t in summary]
manifest={'source_video':str(VIDEO),'source_frames':[START,STOP],'grid_hw':[H,W],'sam3_checkpoint':'./models/SAM3/sam3.pt','sam3_prompt':prompt,'sam3_entrypoint':'sam3.model_builder.build_sam3_video_predictor + src.object_segmentation.segment_and_track','environment':'/home/linzhengan/miniconda3/envs/sam3/bin/python','candidate_tracks':compact,'seed_yellow_component':{'bbox_xyxy':seed_box,'area_px':seed[0][0] if seed else 0,'center_xy':seed[0][3] if seed else None,'roi_xyxy':list(roi)},'note':'all candidate tracks are retained; choose identity only after source overlay and same-frame depth audit'}
(OUT/'sam3_track_metadata.json').write_text(json.dumps(manifest,indent=2)+'\n')

# Save full-resolution-by-grid overlay preview for visual identity audit.
writer=cv2.VideoWriter(str(OUT/'sam3_tracks_preview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),15.0,(W,H))
colors=[(0,255,255),(255,64,0),(0,255,64),(255,0,255),(64,128,255),(255,128,0)]
for idx in range(STOP-START+1):
    frame=cv2.imread(str(FRAMES/f'{idx:06d}.jpg'),cv2.IMREAD_COLOR)
    canvas=frame.copy()
    for ti,t in enumerate(summary):
        m=t['mask_by_replay_frame'].get(idx)
        if m is None:continue
        c=colors[ti%len(colors)]
        overlay=canvas.copy();overlay[m]=c;canvas=cv2.addWeighted(overlay,.42,canvas,.58,0)
        bb=bbox(m)
        if bb:cv2.rectangle(canvas,(bb[0],bb[1]),(bb[2],bb[3]),c,1);cv2.putText(canvas,f't{ti}',(bb[0],max(12,bb[1]-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,c,1)
    if seed_box and idx==0:cv2.rectangle(canvas,(seed_box[0],seed_box[1]),(seed_box[2],seed_box[3]),(255,255,255),1)
    cv2.putText(canvas,f'F{START+idx}  SAM3 prompt: {prompt}',(8,H-9),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    writer.write(canvas)
writer.release()

model.handle_request(request={'type':'close_session','session_id':session})
del model
import gc; gc.collect(); torch.cuda.empty_cache()
print(json.dumps({'session':session,'prompt':prompt,'frame_count':len(frame_map),'tracks':compact,'preview':str(OUT/'sam3_tracks_preview.mp4'),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'},indent=2),flush=True)
