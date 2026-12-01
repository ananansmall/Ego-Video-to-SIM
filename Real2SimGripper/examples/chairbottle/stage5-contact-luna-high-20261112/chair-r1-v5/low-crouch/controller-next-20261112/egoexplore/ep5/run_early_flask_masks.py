import os,sys,pickle,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
ROOT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5")
BASE=ROOT/"ras-mainv3-20261112"; SCENE=BASE/"scene"; OUT=ROOT/"actual-flask-sam3d-20261112"; REPO=BASE/"ras_repo"
sys.path.insert(0,str(REPO)); os.chdir(REPO)
from src.models import load_sam3_image_model
frames={454:66,460:67,467:68}
boxes={454:(666,117,990,435),460:(666,117,990,435),467:(640,300,935,669)}
with open(SCENE/"_pre_dedup_masks.pkl","rb") as f: c=pickle.load(f)
imgs=c["images_dict"]; model=load_sam3_image_model(); out={}; aud={}
for src,fid in frames.items():
    im=imgs[fid]; h,w=im.shape[:2]; x0,y0,x1,y1=boxes[src]
    box=[(x0+x1)/3840,(y0+y1)/1940,(x1-x0)/1920,(y1-y0)/970]
    state=model.set_image(Image.fromarray(im)); state=model.set_text_prompt(state=state,prompt="glass flask")
    state=model.add_geometric_prompt(box=box,label=True,state=state)
    m=state["masks"].detach().cpu().numpy()
    if m.ndim==4: m=m[:,0]
    rows=[]
    for j,q in enumerate(m):
        q=q>0; rows.append({"index":j,"area":int(q.sum())})
    out[src]=m; aud[src]={"ras_frame":fid,"source_frame":src,"source_bbox":boxes[src],"candidates":rows}
    print(src,rows,flush=True)
np.savez_compressed(OUT/"early_flask_masks.npz",**{f"f{k}":v for k,v in out.items()})
(OUT/"early_flask_mask_audit.json").write_text(json.dumps(aud,indent=2)+"\n")
for src,masks in out.items():
    im=Image.fromarray(imgs[frames[src]]).convert("RGB"); h,w=np.array(im).shape[:2]
    panels=[("rgb",im)]
    for j,m in enumerate(masks):
        if j>2: break
        mask=m>0; ov=np.array(im).copy(); ov[mask]=(0.45*ov[mask]+0.55*np.array([255,30,20])).astype(np.uint8)
        panels.append((f"sam3_{j}",Image.fromarray(ov)))
    canvas=Image.new("RGB",(w*len(panels),h+25),"white"); d=ImageDraw.Draw(canvas)
    for j,(name,p) in enumerate(panels): canvas.paste(p,(j*w,25)); d.text((j*w+3,5),f"F{src} {name}",fill="black")
    canvas.save(OUT/f"F{src}_early_mask_preview.jpg",quality=92)
del model; torch.cuda.empty_cache()

