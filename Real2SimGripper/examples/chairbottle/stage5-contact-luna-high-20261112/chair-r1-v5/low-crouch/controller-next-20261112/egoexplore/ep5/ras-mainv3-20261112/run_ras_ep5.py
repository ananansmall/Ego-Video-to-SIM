import json,os,sys,hashlib
from pathlib import Path
from argparse import Namespace
repo=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/ras-mainv3-20261112/ras_repo")
out=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/ras-mainv3-20261112")
video=Path("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4")
sys.path.insert(0,str(repo)); os.chdir(repo)
import mainv3 as ras
from src import models
checkpoint="/cto_studio/linzhengan/mano_ws/vggt-omega/checkpoints/VGGT-Omega-1B-512/vggt_omega_1b_512.pt"
ras.load_vggt_omega_model=lambda: models.load_vggt_omega_model(checkpoint)
ras._resolve_vlm_checkpoint=lambda _p: "manual_ep5_semantic_categories"
ras._load_vlm_model=lambda *_a,**_k: (None,None)
categories={"glass flask":"held by human","oven":"supported by floor","black countertop":"supported by floor","analytical balance":"placed on black countertop"}
stage1=out/"stage1_ep5_manual.json"
stage1.write_text(json.dumps({"source_video":str(video),"source_episode_index":4,"categories_and_relations":categories,"provenance":"manual semantic categories from original EgoExplorer ep5; task description plus reviewed source frames F363-F825; RAS stage1 VLM discovery bypassed, RAS stage2/3 run natively"},indent=2)+"\n")
def stage1_override(_video,_out,_vlm,max_frames_stage1=12,vggt_max_frames=160): return str(stage1),categories
ras.run_stage1=stage1_override
args=Namespace(input_video=str(video),input_images=None,output_path=str(out/"scene"),max_frames=160,max_frames_stage1=12,vggt_model="vggt_omega",vlm_checkpoint="manual_ep5_semantic_categories",enable_stage4=False,enable_stage5=False,enable_stage6=False,enable_physics_validation=False,physics_sim_steps=300,stage4_iterations=8,stage4_temporal_radius=5,stage4_use_mast3r=False)
ras.main(args)

