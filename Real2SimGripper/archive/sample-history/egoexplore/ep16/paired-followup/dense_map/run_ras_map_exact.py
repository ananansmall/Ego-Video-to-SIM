#!/usr/bin/env python3
import argparse, json, tempfile
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from src.vggt_omega_predict import load_vggt_omega_model, vggt_omega_predict, load_and_preprocess_images

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--video',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--frames-json',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    ids=sorted(set(json.loads(a.frames_json.read_text())))
    if not ids: raise ValueError('empty frame list')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(a.video))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if ids[0]<0 or ids[-1]>=count: raise ValueError(f'frame outside source: {ids[-1]} >= {count}')
    with tempfile.TemporaryDirectory(dir=a.out.parent) as td:
        wanted=set(ids); names={}
        for fi in range(ids[-1]+1):
            ok,bgr=cap.read()
            if not ok: raise RuntimeError(f'video ended at {fi}')
            if fi in wanted:
                path=Path(td)/f'{fi:06d}.jpg'
                Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).save(path,quality=96)
                names[fi]=str(path)
        imgs=load_and_preprocess_images([names[i] for i in ids],image_resolution=512)
    cap.release()
    model=load_vggt_omega_model(str(a.checkpoint)).to('cuda')
    pred=vggt_omega_predict(imgs.to('cuda'),model)
    np.savez(a.out,source_frames=np.asarray(ids,np.int64),w2c=pred['extrinsics'],K_mean=pred['intrinsic'],
             points=pred['world_points'],rgb=pred['colors'],confidence=pred['world_points_conf'],depth=pred['depths'])
    ply=a.out.with_suffix('.ply')
    pred['point_cloud_data'].export(str(ply))
    print(json.dumps({'frames':len(ids),'frame_min':ids[0],'frame_max':ids[-1],
      'points_shape':list(pred['world_points'].shape),'depth_shape':list(pred['depths'].shape),
      'npz_bytes':a.out.stat().st_size,'ply_bytes':ply.stat().st_size},indent=2),flush=True)
if __name__=='__main__': main()
