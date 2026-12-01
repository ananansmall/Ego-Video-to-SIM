import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from PIL import Image
from src.vggt_omega_predict import load_vggt_omega_model, vggt_omega_predict, load_and_preprocess_images
p=argparse.ArgumentParser(); p.add_argument("--video",type=Path,required=True); p.add_argument("--checkpoint",type=Path,required=True); p.add_argument("--output",type=Path,required=True); p.add_argument("--max-frames",type=int,default=50); a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
c=cv2.VideoCapture(str(a.video)); n=int(c.get(cv2.CAP_PROP_FRAME_COUNT)); frames=np.unique(np.linspace(0,n-1,min(n,a.max_frames),dtype=np.int64)); c.release(); print("source frame count",n,"selected",len(frames),flush=True)
with TemporaryDirectory(dir=a.output) as tmp:
 c=cv2.VideoCapture(str(a.video)); names=[]; wanted=set(frames.tolist())
 for i in range(int(frames[-1])+1):
  ok,f=c.read()
  if not ok: break
  if i in wanted:
   q=Path(tmp)/f"{i:06d}.jpg"; Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)).save(q,quality=96); names.append(str(q))
 c.release(); imgs=load_and_preprocess_images(names,image_resolution=512)
model=load_vggt_omega_model(str(a.checkpoint)).to("cuda"); pred=vggt_omega_predict(imgs.to("cuda"),model); pred["point_cloud_data"].export(str(a.output/"ras_raw.ply")); np.savez(a.output/"ras_raw.npz",source_frames=frames,w2c=pred["extrinsics"],K_mean=pred["intrinsic"],points=pred["world_points"],rgb=pred["colors"],confidence=pred["world_points_conf"],depth=pred["depths"]); print("RAS map saved",len(frames),pred["world_points"].shape,flush=True)
