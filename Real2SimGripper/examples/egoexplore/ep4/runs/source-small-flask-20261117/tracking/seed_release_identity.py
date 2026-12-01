"""Recover a source-reviewed object identity from an independent post-release prompt."""
import json,os,sys
from pathlib import Path
import cv2,numpy as np
repo=Path.cwd()
root=repo/"examples/egoexplore/ep4/runs/source-small-flask-20261117"
ras=repo/"examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene"
start=json.loads((root/"masks/sam3_box_seed/seed_metadata.json").read_text())
video=start["source_video"]
F=int(sys.argv[1]); x,y,ww,hh=map(float,sys.argv[2:6])
out=root/"tracking/release_seed"
rgbdir=out/"frames"
rgbdir.mkdir(parents=True,exist_ok=True)
h,w=start["grid_hw"]
box=[x/w,y/h,ww/w,hh/h]
cap=cv2.VideoCapture(video)
cap.set(cv2.CAP_PROP_POS_FRAMES,F)
ok,bgr=cap.read();assert ok
rgb=cv2.resize(bgr,(w,h))
cv2.imwrite(str(rgbdir/"000000.jpg"),rgb)
sys.path.insert(0,str(ras));os.chdir(ras)
from sam3.model_builder import build_sam3_video_predictor
model=build_sam3_video_predictor(checkpoint_path="./models/SAM3/sam3.pt")
session=model.handle_request(dict(type="start_session",resource_path=str(rgbdir)))["session_id"]
res=model.handle_request(dict(type="add_prompt",session_id=session,frame_index=0,
     text="small clear flask",bounding_boxes=[box],bounding_box_labels=[1]))["outputs"]
masks=np.asarray(res["out_binary_masks"]).reshape(-1,h,w).astype(bool); assert len(masks)
roi=np.zeros((h,w),bool);roi[int(y):int(y+hh),int(x):int(x+ww)]=True
score=[float(np.count_nonzero(a&roi)/np.count_nonzero(a|roi)) for a in masks]
mask=masks[int(np.argmax(score))]
assert mask.sum()>100 and max(score)>.2
np.savez_compressed(out/"release_mask.npz",source_frame=F,mask=mask,box=box)
view=rgb.copy()
view[mask]=(.4*view[mask]+.6*np.array([0,255,255])).astype(np.uint8)
cv2.imwrite(str(out/"release_overlay.png"),view)
(out/"release_mask.json").write_text(json.dumps(dict(source_frame=F,source_video=video,mask_pixels=int(mask.sum()),
  box_norm=box,roi_iou=max(score),scope="Original video identity reviewed at independently visible release"),indent=2)+"\n")
print(F,int(mask.sum()),max(score),flush=True)
model.handle_request(dict(type="close_session",session_id=session))

