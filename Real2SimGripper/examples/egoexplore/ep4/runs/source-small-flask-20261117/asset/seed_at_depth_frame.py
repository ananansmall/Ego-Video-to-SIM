"""Diagnose the same-frame small-flask mask at an available metric depth frame."""
import json, os,sys
from pathlib import Path
import cv2,numpy as np

repo=Path.cwd()
run=repo/"examples/egoexplore/ep4/runs/source-small-flask-20261117"
repo_ras=repo/"examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene"
origin=json.loads((run/"masks/sam3_box_seed/seed_metadata.json").read_text())
video_path=origin["source_video"]
frame=int(sys.argv[1])
out=run/f"asset/depth_seed_{frame}"
frames=out/"input"
frames.mkdir(parents=True,exist_ok=True)
h,w=origin["grid_hw"]
mask=np.load(run/"masks/sam3_box_seed/seed_masks.npz")["out_binary_masks"][0].astype(bool)
video=cv2.VideoCapture(video_path)
video.set(cv2.CAP_PROP_POS_FRAMES,origin["source_frame"])
ok,old=video.read()
assert ok
old=cv2.resize(old,(w,h)); gray=cv2.cvtColor(old,cv2.COLOR_BGR2GRAY)
step=1 if frame>=origin["source_frame"] else -1
img=old
for f in range(origin["source_frame"]+step,frame+step,step):
    if step<0:
        video.set(cv2.CAP_PROP_POS_FRAMES,f)
    ok,img=video.read()
    assert ok
    img=cv2.resize(img,(w,h))
    current=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    flow=cv2.calcOpticalFlowFarneback(current,gray,None,.5,3,19,3,5,1.2,0)
    u,v=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    mask=cv2.remap(mask.astype(np.uint8),u+flow[...,0],v+flow[...,1],cv2.INTER_NEAREST)>0
    gray=current
y,x=np.where(mask)
clip=lambda lo,hi,n:(max(0,int(lo)-5),min(n,int(hi)+6))
x0,x1=clip(min(x),max(x),w); y0,y1=clip(min(y),max(y),h)
box=[x0/w,y0/h,(x1-x0)/w,(y1-y0)/h]
cv2.imwrite(str(frames/"000000.jpg"),img,[cv2.IMWRITE_JPEG_QUALITY,98])
sys.path.insert(0,str(repo_ras))
os.chdir(repo_ras)
from sam3.model_builder import build_sam3_video_predictor
model=build_sam3_video_predictor(checkpoint_path="./models/SAM3/sam3.pt")
session=model.handle_request(dict(type="start_session",resource_path=str(frames)))["session_id"]
response=model.handle_request(dict(type="add_prompt",session_id=session,frame_index=0,text="small yellow flask",
    bounding_boxes=[box],bounding_box_labels=[1]))["outputs"]
assert len(response["out_obj_ids"])>0
masks=np.asarray(response["out_binary_masks"]).reshape(-1,h,w).astype(bool)
scores=[float(np.count_nonzero(a&mask)/np.count_nonzero(a|mask)) for a in masks]
i=int(np.argmax(scores))
target=masks[i]
metrics=dict(source_video=video_path,source_frame=frame,anchor_frame=origin["source_frame"],initial_roi_xywh_norm=box,
             seed_warp_mask_iou=scores[i],mask_pixels=int(target.sum()))
assert target.sum()>=100 and scores[i]>=.45,metrics
np.savez_compressed(out/"same_frame_mask.npz",source_frame=frame,mask=target)
overlay=img.copy();overlay[target]=((.4*overlay[target]+.6*np.array([0,255,255]))).astype(np.uint8)
cv2.imwrite(str(out/"mask_overlay.png"),overlay)
(out/"mask_metadata.json").write_text(json.dumps(metrics,indent=2)+"\n")
print(metrics,flush=True)
model.handle_request(dict(type="close_session",session_id=session))

