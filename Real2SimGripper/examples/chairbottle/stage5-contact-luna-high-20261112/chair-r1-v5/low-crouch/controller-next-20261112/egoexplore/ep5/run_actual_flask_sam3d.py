import os, sys, json, pickle, gc
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5")
BASE=ROOT/"ras-mainv3-20261112"
SCENE=BASE/"scene"
OUT=ROOT/"actual-flask-sam3d-20261112"
OUT.mkdir(parents=True,exist_ok=True)
REPO=BASE/"ras_repo"
sys.path.insert(0,str(REPO))
os.chdir(REPO)
from src.models import load_sam3_image_model
from src.instance_generation import generate_3d_asset_in_subprocess
FRAME_MAP={509:74,584:85,708:103}
BOXES={509:(642,425,900,969),584:(672,433,811,617),708:(454,66,568,220)}
with open(SCENE/"_pre_dedup_masks.pkl","rb") as f: cache=pickle.load(f)
colors=cache["images_dict"]
world_points=np.asarray(cache["world_points"])
extrinsics=np.stack([np.loadtxt(p) for p in sorted((SCENE/"extrinsics").glob("*.txt"),key=lambda p:int(p.stem))])
print("cache",len(colors),world_points.shape,extrinsics.shape,flush=True)
model=load_sam3_image_model()
saved={}
audit={"source_video":"/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4","ras_frame_map":FRAME_MAP,"boxes_source_1920x970":BOXES,"candidate_metrics":{}}
for src,fid in FRAME_MAP.items():
    im=colors[fid]
    h,w=im.shape[:2]
    x0,y0,x1,y1=BOXES[src]
    box=[(x0+x1)/3840,(y0+y1)/1940,(x1-x0)/1920,(y1-y0)/970]
    state=model.set_image(Image.fromarray(im))
    state=model.set_text_prompt(state=state,prompt="glass flask")
    variants={}
    for mode in ("text","positive","positive_negative"):
        if mode!="text":
            model.reset_all_prompts(state); state=model.set_image(Image.fromarray(im))
            state=model.set_text_prompt(state=state,prompt="glass flask")
            state=model.add_geometric_prompt(box=box,label=True,state=state)
        if mode=="positive_negative" and src==509:
            neg=(650,540,692,840)
            nbox=[(neg[0]+neg[2])/3840,(neg[1]+neg[3])/1940,(neg[2]-neg[0])/1920,(neg[3]-neg[1])/970]
            state=model.add_geometric_prompt(box=nbox,label=False,state=state)
        masks=state["masks"].detach().cpu().numpy()
        if masks.ndim==4: masks=masks[:,0]
        elif masks.ndim==2: masks=masks[None]
        x0i,x1i=int(x0*w/1920),int(x1*w/1920)
        y0i,y1i=int(y0*h/970),int(y1*h/970)
        rows=[]
        for j,m in enumerate(masks):
            m=np.asarray(m)>0
            area=int(m.sum()); inside=int(m[y0i:y1i,x0i:x1i].sum())
            rows.append({"index":j,"area":area,"inside_box":inside,"box_coverage":inside/max(1,(y1i-y0i)*(x1i-x0i))})
        variants[mode]=masks
        audit["candidate_metrics"].setdefault(str(src),{})[mode]=rows
        print("frame",src,mode,rows,flush=True)
    saved[src]=variants
np.savez_compressed(OUT/"sam3_candidates.npz",**{f"f{src}_{mode}":m for src,v in saved.items() for mode,m in v.items()})
(OUT/"mask_candidate_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
del model; gc.collect(); torch.cuda.empty_cache()

