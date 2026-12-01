import os,json,sys,hashlib,tempfile
from pathlib import Path
from argparse import Namespace
import numpy as np
import cv2
from PIL import Image
base=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5")
attempt=base/"ras-mainv3-20261112"
repo=attempt/"ras_repo"
out=base/"ras-mainv3-ep5-reduced-20261112"
scene=out/"scene"
video=Path("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4")
selected=[0,110,210,280,303,330,363,380,394,400,420,447,455,462,469,475,508,518,550,578,584,586,620,710,825,930,1094]
out.mkdir(parents=True,exist_ok=True);(out/"rgb_selected").mkdir(exist_ok=True)
sys.path.insert(0,str(repo));os.chdir(repo)
import mainv3 as ras
import src.vggt_omega_predict as omega
from src import models
checkpoint="/cto_studio/linzhengan/mano_ws/vggt-omega/checkpoints/VGGT-Omega-1B-512/vggt_omega_1b_512.pt"
ras.load_vggt_omega_model=lambda:models.load_vggt_omega_model(checkpoint)
ras._resolve_vlm_checkpoint=lambda _p:"manual_ep5_semantic_categories"
ras._load_vlm_model=lambda *_a,**_k:(None,None)
def load_selected(path,max_frames,image_resolution=512):
 cap=cv2.VideoCapture(str(path))
 if not cap.isOpened():raise RuntimeError(f"Cannot open source video {path}")
 fps=cap.get(cv2.CAP_PROP_FPS); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
 if count!=1095 or abs(fps-29.97)>0.1:raise RuntimeError(f"Expected original ep5: 1095@29.97, got {count}@{fps}")
 files=[]
 for j,frame_id in enumerate(selected):
  cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id);ok,frame=cap.read()
  if not ok:raise RuntimeError(f"Cannot decode source frame {frame_id}")
  p=out/"rgb_selected"/f"{j:05d}.jpg"
  Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).save(p,quality=96)
  files.append(str(p))
 cap.release()
 from vggt_omega.utils.load_fn import load_and_preprocess_images
 return load_and_preprocess_images(files,image_resolution=image_resolution)
omega.load_vggt_omega_frames=load_selected
# Store exact sampled-to-source correspondence before running any native stage.
(out/"frame_index_map.json").write_text(json.dumps({"source_video":str(video),"source_fps":29.97,"source_frame_count":1095,"model_frame_to_source_frame":{str(i):int(f) for i,f in enumerate(selected)},"source_event_brackets":{"oven_open":363,"hand_approach_and_occlusion":[394,448],"extraction":[455,469],"carried_shape":[508,518],"release_visual":[584,586],"settled_static":[710,825]}},indent=2)+"\n")
categories={"glass flask":"held by hand","oven":"supported by floor","black countertop":"supported by floor","analytical balance":"placed on black countertop"}
stage1=out/"stage1_ep5_manual.json"
stage1.write_text(json.dumps({"source_video":str(video),"source_episode_index":4,"categories_and_relations":categories,"provenance":"manual semantic categories from original ep5; reviewed source frame windows; native RAS stage2/3 retained"},indent=2)+"\n")
ras.run_stage1=lambda *_a,**_k:(str(stage1),categories)
orig=ras.segment_wall_and_floor
def sparse_floor_wall(images,sam3_image_model):
 # Native image-model calls over nine source-anchor frames; points remain indexed to the full selected RGB-D set.
 desired=set(selected.index(f) for f in (303,363,380,400,455,508,584,710,825))
 floor_prompts=("floor","ground","horizontal surface","counter","shelf","tabletop")
 wall_prompts=("wall","door","cabinet","vertical surface")
 import torch
 from PIL import Image as PILImage
 walls=[];floors=[]
 for i in sorted(desired):
  state=sam3_image_model.set_image(PILImage.fromarray(images[i]))
  for group,target in ((floor_prompts,floors),(wall_prompts,walls)):
   for prompt in group:
    sam3_image_model.reset_all_prompts(state)
    state=sam3_image_model.set_text_prompt(state=state,prompt=prompt)
    for mask in state["masks"].cpu().numpy():
     m=np.atleast_2d(mask)
     if m.ndim==3:m=m[0]
     if np.sum(m)>500:target.append({"frame_id":i,"mask":m,"prompt":prompt})
 return walls,floors
ras.segment_wall_and_floor=sparse_floor_wall
args=Namespace(input_video=str(video),input_images=None,output_path=str(scene),max_frames=len(selected),max_frames_stage1=12,vggt_model="vggt_omega",vlm_checkpoint="manual_ep5_semantic_categories",enable_stage4=False,enable_stage5=False,enable_stage6=False,enable_physics_validation=False,physics_sim_steps=300,stage4_iterations=8,stage4_temporal_radius=5,stage4_use_mast3r=False)
ras.main(args)

