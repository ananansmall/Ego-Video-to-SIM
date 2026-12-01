#!/usr/bin/env python3
"""Chairbottle native vs optimized pad-center visualization in separate worlds."""
import csv, json, subprocess
from pathlib import Path
import cv2
import imageio_ffmpeg
import numpy as np

ROOT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
OUT=ROOT/"examples/r1_multicontact/runs/pad-trajectories-20261117/chair"
STAGE0=ROOT/"examples/retarget-checks/chairbottle/chairbottle_exec_trace.npz"
NATIVE=Path("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/chairbottle/ef3r_right_targets.npz")
RED=ROOT/"examples/r1_multicontact/runs/contact-policy-20261117/chairbottle/wood-white-376/replay-tracking-margin/multicontact_trace.npz"
SOURCE=ROOT/"examples/r1_multicontact/runs/contact-policy-20261117/chairbottle/wood-white-376/replay-tracking-margin/source_and_sim.mp4"
FIRST,LAST=216,591
FPS=15.0
W,H=1280,720
SOURCE_PANE_W=406

def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}

def world_range(points,axes):
    xy=points[:,axes]
    lo=xy.min(0); hi=xy.max(0)
    span=np.maximum(hi-lo,.02)
    margin=np.maximum(span*.10,.01)
    return lo-margin,hi+margin

def draw_projection(canvas,x0,panel_w,y0,panel_h,points,axes,axis_names,title,color,ranges,idx):
    cv2.rectangle(canvas,(x0,y0),(x0+panel_w-1,y0+panel_h-1),(250,250,250),-1)
    ink=(40,42,48); grid=(216,218,222)
    cv2.putText(canvas,title,(x0+12,y0+22),cv2.FONT_HERSHEY_SIMPLEX,.50,ink,1,cv2.LINE_AA)
    left=x0+54; right=x0+panel_w-14; top=y0+36; bottom=y0+panel_h-36
    lo,hi=ranges
    px_w=right-left; px_h=bottom-top
    span=np.maximum(hi-lo,1e-9)
    scale=min(px_w/span[0],px_h/span[1])
    used=np.array([span[0]*scale,span[1]*scale])
    origin=np.array([left+(px_w-used[0])/2,top+(px_h-used[1])/2])
    def project(p):
        q=np.asarray(p).reshape(-1,3)[:,axes]
        xy=origin+(q-lo)*scale
        xy[:,1]=top+px_h-(xy[:,1]-top)
        return np.rint(xy).astype(np.int32)
    for k in range(6):
        frac=k/5
        x=round(left+frac*px_w); y=round(top+frac*px_h)
        cv2.line(canvas,(x,top),(x,bottom),grid,1)
        cv2.line(canvas,(left,y),(right,y),grid,1)
        tx=lo[0]+frac*(hi[0]-lo[0])
        ty=hi[1]-frac*(hi[1]-lo[1])
        cv2.putText(canvas,f"{tx:.2f}",(x-18,bottom+17),cv2.FONT_HERSHEY_SIMPLEX,.30,ink,1,cv2.LINE_AA)
        cv2.putText(canvas,f"{ty:.2f}",(x0+5,y+4),cv2.FONT_HERSHEY_SIMPLEX,.30,ink,1,cv2.LINE_AA)
    cv2.putText(canvas,f"{axis_names[0]} (m)",(right-70,y0+panel_h-7),cv2.FONT_HERSHEY_SIMPLEX,.32,ink,1,cv2.LINE_AA)
    cv2.putText(canvas,f"{axis_names[1]} (m)",(x0+6,y0+panel_h-7),cv2.FONT_HERSHEY_SIMPLEX,.32,ink,1,cv2.LINE_AA)
    pref=points[:idx+1]
    if len(pref)>1:
        cv2.polylines(canvas,[project(pref)],False,color,7,cv2.LINE_AA)
    if len(pref):
        cv2.circle(canvas,tuple(project(pref[-1])[0]),7,color,-1,cv2.LINE_AA)

def draw_world(canvas,x0,panel_w,title,points,color,idx):
    # Each world has its own fixed limits; no cross-world transform or shared limits.
    panel=(247,248,250)
    cv2.rectangle(canvas,(x0,0),(x0+panel_w-1,H-1),panel,-1)
    cv2.putText(canvas,title,(x0+12,28),cv2.FONT_HERSHEY_SIMPLEX,.58,(25,25,25),1,cv2.LINE_AA)
    cv2.putText(canvas,"Independent metric coordinates",(x0+12,49),cv2.FONT_HERSHEY_SIMPLEX,.38,(65,65,65),1,cv2.LINE_AA)
    draw_projection(canvas,x0+5,panel_w-10,66,290,points,(0,1),("X","Y"),"XY - top view",color,world_range(points,(0,1)),idx)
    draw_projection(canvas,x0+5,panel_w-10,366,290,points,(0,2),("X","Z"),"XZ - side view",color,world_range(points,(0,2)),idx)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    s0=load(STAGE0); native=load(NATIVE); red=load(RED)
    frame_to_row={int(f):i for i,f in enumerate(s0["frame"])}
    frames=red["source_frames"].astype(int)
    assert np.array_equal(frames,np.arange(FIRST,LAST+1))
    idx=np.array([frame_to_row[int(f)] for f in frames],int)
    black=s0["pad_target"][idx].astype(float)
    valid=native["valid"][frames]&np.isfinite(black).all(1)
    optimized=red["commanded_pad"][:,:3,3].astype(float)
    valid &= np.isfinite(optimized).all(1)
    assert valid.all(),f"unexpected invalid rows: {np.flatnonzero(~valid).tolist()}"
    cap=cv2.VideoCapture(str(SOURCE))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(frames)
    source_fps=float(cap.get(cv2.CAP_PROP_FPS))
    assert abs(source_fps-FPS)<1e-6,source_fps
    out=OUT/"chairbottle_stage0_vs_optimized.mp4"
    temp=OUT/"chairbottle_stage0_vs_optimized_intermediate.mp4"
    writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*"mp4v"),FPS,(W,H))
    assert writer.isOpened()
    csv_path=OUT/"chairbottle_stage0_vs_optimized.csv"
    with csv_path.open("w",newline="") as f:
        cw=csv.writer(f)
        cw.writerow(["source_frame","native_observation_valid","stage0_x_m","stage0_y_m","stage0_z_m","optimized_x_m","optimized_y_m","optimized_z_m"])
        for i,frame in enumerate(frames):
            cw.writerow([int(frame),int(valid[i]),*black[i],*optimized[i]])
            cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            ok,img=cap.read()
            assert ok,f"missing paired source video row {i}"
            # source_and_sim.mp4 has source RGB in the left 406px; discard its simulation panes.
            # Remove the embedded source_and_sim title strip, then use our own frame label.
            src=img[40:,:SOURCE_PANE_W]
            canvas=np.zeros((H,W,3),np.uint8); canvas[:]=(18,19,21)
            h0,w0=src.shape[:2]; pane_h=H-72; scale=min(SOURCE_PANE_W/w0,pane_h/h0)
            rw,rh=round(w0*scale),round(h0*scale)
            resized=cv2.resize(src,(rw,rh),interpolation=cv2.INTER_AREA)
            x=(SOURCE_PANE_W-rw)//2; y=34+(pane_h-rh)//2
            canvas[y:y+rh,x:x+rw]=resized
            cv2.putText(canvas,f"Chairbottle source RGB  |  F{int(frame)}",(12,24),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),1,cv2.LINE_AA)
            cv2.putText(canvas,f"{i+1}/{len(frames)}  |  playback {FPS:g} fps",(12,H-10),cv2.FONT_HERSHEY_SIMPLEX,.40,(245,245,245),1,cv2.LINE_AA)
            mid=SOURCE_PANE_W
            draw_world(canvas,mid,(W-mid)//2,"STAGE 0 - native world",black,(25,25,25),i)
            draw_world(canvas,mid+(W-mid)//2,(W-mid+1)//2,"OPTIMIZED - R1 world",optimized,(35,45,225),i)
            cv2.putText(canvas,"Worlds are unregistered; no cross-world position or distance comparison.",
                        (mid+14,H-18),cv2.FONT_HERSHEY_SIMPLEX,.38,(30,30,30),1,cv2.LINE_AA)
            writer.write(canvas)
    cap.release(); writer.release()
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg,"-y","-i",str(temp),"-c:v","libx264","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart","-an",str(out)],
                   check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    temp.unlink()
    manifest={
        "dataset":"Chairbottle","video":str(out),"csv":str(csv_path),
        "frames":int(len(frames)),"valid_rows":int(valid.sum()),
        "source_frame_range":[int(frames[0]),int(frames[-1])],
        "source_video":str(SOURCE),"source_frame_extraction":"cropped original source RGB pane from synchronized source_and_sim.mp4; video frame i corresponds to source frame 216+i",
        "output_fps":FPS,"source_and_sim_fps":source_fps,"resolution":[W,H],
        "codec":"H.264/libx264","pixel_format":"yuv420p","faststart":True,
        "stage0_source":str(STAGE0)+":pad_target; rows joined by frame; validity mask from "+str(NATIVE)+":valid",
        "optimized_source":str(RED)+":commanded_pad; source_frames 216-591",
        "view":"Source RGB left; fixed metric XY and XZ orthographic plots right. Stage 0 and optimized poses are in separate adjacent panels.",
        "worlds_registered":False,"forced_alignment":False,"cross_world_delta_reported":False,
        "registration_note":"Worlds are explicitly independent. Full-source registration attempt failed as documented in examples/chairbottle/chair-full-luna-20261116/full-source-registration.log.",
        "trajectory_note":"Black is Stage 0 source-native pad_target; red is optimized commanded_pad. Only the matching source frame index is shared."
    }
    manifest_path=OUT/"chairbottle_stage0_vs_optimized_provenance.json"
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"video":str(out),"csv":str(csv_path),"provenance":str(manifest_path),
                      "frames":len(frames),"valid":int(valid.sum()),"source_range":[int(frames[0]),int(frames[-1])],
                      "fps":FPS,"resolution":[W,H],"codec":"H.264/yuv420p"},indent=2))

if __name__=="__main__": main()

