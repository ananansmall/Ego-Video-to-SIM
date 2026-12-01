#!/usr/bin/env python3
"""Render synchronized source RGB and fixed metric pad-center trajectory views."""
import argparse, csv, json, tarfile, subprocess
from pathlib import Path
import cv2
import numpy as np

ROOT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
RUN=ROOT/"examples/r1_multicontact/runs/humannet-alignment-20261117"
OUT=ROOT/"examples/r1_multicontact/runs/pad-trajectories-20261117/datasets"

def load_npz(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}

def hot3d_case():
    prior=load_npz(ROOT/"examples/r1_multicontact/runs/shared-time-20261117/bimanual/clip002088_hand_prior_comparison.npz")
    comp=json.loads((RUN/"render/ik_comparison/fk_comparison.json").read_text())
    T=np.asarray(comp["fixture_from_source"],float)
    native=np.einsum("ij,njk->nik",T,prior["T_world_pad_native_right"].astype(float))
    package=load_npz(RUN/"render/ik_comparison/after/paired_targets.npz")
    red=package["T_world_pad"].astype(float)
    obj=package["T_world_object"].astype(float)
    frames=package["src_frames"].astype(int)
    valid=np.isfinite(native[:,:3,3]).all(1)&np.isfinite(red[:,:3,3]).all(1)
    tar_path=Path("/cto_studio/linzhengan/dataset/hot3d/train_aria/clip-002088.tar")
    tf=tarfile.open(tar_path,"r")
    return dict(name="HOT3D - patterned cup",kind="hot3d",frames=frames,
                black=native[:,:3,3],red=red[:,:3,3],obj=obj[:,:3,3],valid=valid,
                tar=tf,source_video=None,source_stream="image_1201-1.jpg",source_fps=30.0,source_rotation="90 degrees clockwise",
                video_name="hot3d_cup.mp4",csv_name="hot3d_cup_pad_trajectory.csv",
                native_ref="clip002088_hand_prior_comparison.npz:T_world_pad_native_right; transformed by fixture_from_source",
                red_ref="render/ik_comparison/after/paired_targets.npz:T_world_pad (optimized commanded target; this kinematic package has no commanded_pad trace field)",
                stage0_description="Exact legacy native R1 pad pose from official decoded right MANO hand prior, mapped into saved R1 fixture coordinates.",
                source_ref=str(tar_path), support="HOT3D clip-002088 image stream 1201-1; fixed orthographic R1 fixture views on right; no RGB-to-simulation reprojection.")

def hoi4d_case():
    hand=load_npz(RUN/"source_audit/metric_hawor_hand.npz")
    bpair=load_npz(RUN/"hoi4d-pitch-preflight/before/paired_targets.npz")
    after=load_npz(RUN/"hoi4d-clearance-guard/after/paired_targets.npz")
    trace=load_npz(RUN/"hoi4d-clearance-guard/after/physics/multicontact_trace.npz")
    frames=after["src_frames"].astype(int)
    assert np.array_equal(frames,bpair["src_frames"]) and np.array_equal(frames,trace["source_frames"])
    assert np.array_equal(frames,hand["source_frames"][frames])
    joints=hand["joints_fixture_world_m"][frames]
    # Exact native Stage 0 conversion from the project helper; PAD_FWD from R1 robot config.
    import importlib.util
    spec=importlib.util.spec_from_file_location("large_range_track",str(ROOT/"scripts/large_range_track.py"))
    lrt=importlib.util.module_from_spec(spec); spec.loader.exec_module(lrt)
    pad_fwd=0.0369
    black=np.full((len(frames),3),np.nan,float)
    for i,row in enumerate(joints):
        if not hand["valid"][frames[i]] or not np.isfinite(row[[0,4,8]]).all():
            continue
        p,R,_=lrt.mano_gripper_pose(row[0],row[4],row[8],side="right")
        black[i]=p+R[:,0]*pad_fwd
    red=trace["commanded_pad"][:,:3,3].astype(float)
    obj=trace["actual_object"][:,:3,3].astype(float)
    valid=hand["valid"][frames]&np.isfinite(black).all(1)&np.isfinite(red).all(1)
    cap=cv2.VideoCapture("/cto_studio/linzhengan/dataset/hoi4d/mp4/ZY20210800001_H1_C5_N15_S57_s03_T1.mp4")
    assert cap.isOpened()
    return dict(name="HOI4D - carton pick-place",kind="hoi4d",frames=frames,
                black=black,red=red,obj=obj,valid=valid,
                tar=None,source_video=cap,source_stream="original RGB frame",source_fps=float(cap.get(cv2.CAP_PROP_FPS)),source_rotation="none",
                video_name="hoi4d_carton.mp4",csv_name="hoi4d_carton_pad_trajectory.csv",
                native_ref="source_audit/metric_hawor_hand.npz:joints_fixture_world_m, valid; scripts/large_range_track.py::mano_gripper_pose(j0,j4,j8) + 0.0369 m PAD_FWD",
                red_ref="hoi4d-clearance-guard/after/physics/multicontact_trace.npz:commanded_pad",
                stage0_description="Metric source hand landmarks converted to native R1 pad center; not the wrist point.",
                source_ref="/cto_studio/linzhengan/dataset/hoi4d/mp4/ZY20210800001_H1_C5_N15_S57_s03_T1.mp4",
                support="Original HOI4D RGB shown beside fixed orthographic R1 fixture views; no RGB-to-simulation reprojection.")

def image_for(case,frame):
    if case["kind"]=="hot3d":
        member=f"{int(frame):06d}.image_1201-1.jpg"
        data=case["tar"].extractfile(member).read()
        img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        return cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE)
    cap=case["source_video"]
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame))
    ok,img=cap.read()
    if not ok: raise RuntimeError(f"cannot read source frame {frame}")
    return img

def put_text(img,text,pos,scale=.52,color=(20,20,20),thickness=1):
    cv2.putText(img,text,pos,cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)

def fit_image(img,w,h):
    out=np.zeros((h,w,3),np.uint8)
    ih,iw=img.shape[:2]
    s=min(w/iw,h/ih)
    nw,nh=max(1,round(iw*s)),max(1,round(ih*s))
    im=cv2.resize(img,(nw,nh),interpolation=cv2.INTER_AREA)
    x=(w-nw)//2; y=(h-nh)//2
    out[y:y+nh,x:x+nw]=im
    return out

def make_ranges(case):
    allp=np.concatenate([case["black"][case["valid"]],case["red"][case["valid"]]],axis=0)
    projections=[((0,1),"XY - top (m)"),((0,2),"XZ - side (m)"),((1,2),"YZ - front (m)")]
    ranges=[]
    for (a,b),title in projections:
        v=allp[:,[a,b]]
        lo=v.min(0); hi=v.max(0)
        span=np.maximum(hi-lo,.04)
        margin=np.maximum(span*.10,.02)
        ranges.append((title,lo-margin,hi+margin,(a,b)))
    return ranges

def draw_world_panel(panel,case,idx,ranges):
    panel[:]=(246,247,249)
    ph,pw=panel.shape[:2]
    put_text(panel,"Fixed metric views in the R1 fixture frame (m)", (14,25),.54,(25,25,25),1)
    put_text(panel,"Black: source-native Stage 0     Red: optimized R1 pad command",
             (14,47),.38,(55,55,55),1)
    starts=[58,278,498]
    row_h=208
    colors=dict(black=(30,30,30),red=(35,45,225),grid=(215,218,222),ink=(45,48,54))
    for (title,lo,hi,(a,b)),y0 in zip(ranges,starts):
        top=y0+20; bottom=y0+row_h-20; left=56; right=pw-18
        put_text(panel,title,(14,y0+14),.44,colors["ink"],1)
        panel[top:bottom,left:right]=(250,250,250)
        for k in range(6):
            x=left+round(k*(right-left)/5)
            y=top+round(k*(bottom-top)/5)
            cv2.line(panel,(x,top),(x,bottom),colors["grid"],1)
            cv2.line(panel,(left,y),(right,y),colors["grid"],1)
        put_text(panel,f"{lo[0]:.2f}",(left,bottom+16),.31,colors["ink"],1)
        put_text(panel,f"{hi[0]:.2f}",(right-42,bottom+16),.31,colors["ink"],1)
        put_text(panel,f"{hi[1]:.2f}",(7,top+5),.31,colors["ink"],1)
        put_text(panel,f"{lo[1]:.2f}",(7,bottom),.31,colors["ink"],1)
        def xy(points):
            q=np.asarray(points).reshape(-1,3)[:,[a,b]]
            x=left+(q[:,0]-lo[0])/(hi[0]-lo[0])*(right-left)
            y=bottom-(q[:,1]-lo[1])/(hi[1]-lo[1])*(bottom-top)
            return np.rint(np.column_stack([x,y])).astype(np.int32)
        # Draw each contiguous finite segment so missing source rows never become fake bridges.
        for key,color,width in (("black",colors["black"],10),("red",colors["red"],5)):
            values=case[key][:idx+1]
            mask=np.isfinite(values).all(1)
            if key=="black": mask &= case["valid"][:idx+1]
            segment=[]
            for point,keep in zip(values,mask):
                if keep: segment.append(point)
                else:
                    if len(segment)>1: cv2.polylines(panel,[xy(segment)],False,color,width,cv2.LINE_AA)
                    segment=[]
            if len(segment)>1: cv2.polylines(panel,[xy(segment)],False,color,width,cv2.LINE_AA)
        if case["valid"][idx] and np.isfinite(case["black"][idx]).all():
            cv2.circle(panel,tuple(xy(case["black"][idx])[0]),9,colors["black"],-1,cv2.LINE_AA)
        if np.isfinite(case["red"][idx]).all():
            cv2.circle(panel,tuple(xy(case["red"][idx])[0]),6,colors["red"],-1,cv2.LINE_AA)
    return panel

def render(case):
    OUT.mkdir(parents=True,exist_ok=True)
    w,h=1280,720
    ranges=make_ranges(case)
    mp4=OUT/case["video_name"]
    intermediate=mp4.with_name(mp4.stem+"_intermediate.mp4")
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*"mp4v"),case["source_fps"],(w,h))
    if not writer.isOpened(): raise RuntimeError(f"cannot open {mp4}")
    valid_rows=np.flatnonzero(case["valid"])
    csv_path=OUT/case["csv_name"]
    with csv_path.open("w",newline="") as f:
        cw=csv.writer(f); cw.writerow(["row","source_frame","valid","stage0_x_m","stage0_y_m","stage0_z_m","optimized_x_m","optimized_y_m","optimized_z_m","object_x_m","object_y_m","object_z_m","stage0_to_optimized_mm"])
        for i,(frame,ok) in enumerate(zip(case["frames"],case["valid"])):
            b=case["black"][i]; r=case["red"][i]; o=case["obj"][i]
            delta=float(np.linalg.norm(b-r)*1000) if ok else float("nan")
            cw.writerow([i,int(frame),int(ok),*b,*r,*o,delta])
            canvas=np.zeros((h,w,3),np.uint8); canvas[:]=(17,18,20)
            # Source RGB panel, shown beside (not reprojected into) the fixed simulation-frame views.
            src=image_for(case,int(frame))
            left=fit_image(src,640,625)
            canvas[50:675,:640]=left
            put_text(canvas,case["name"]+" - original source RGB",(14,30),.62,(240,240,240),1)
            put_text(canvas,f"source frame {int(frame)}  |  {i+1}/{len(case['frames'])}  |  t={i/case['source_fps']:.2f}s  |  source fps={case['source_fps']:g}",(14,704),.43,(240,240,240),1)
            panel=np.zeros((h,640,3),np.uint8)
            draw_world_panel(panel,case,i,ranges)
            canvas[:,640:]=panel
            writer.write(canvas)
    writer.release()
    import imageio_ffmpeg
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg,"-y","-i",str(intermediate),"-c:v","libx264","-threads","2",
                    "-pix_fmt","yuv420p","-movflags","+faststart","-an",str(mp4)],
                   check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    intermediate.unlink()
    if case["kind"]=="hot3d": case["tar"].close()
    if case["source_video"] is not None: case["source_video"].release()
    valid_delta=np.linalg.norm(case["black"][case["valid"]]-case["red"][case["valid"]],axis=1)*1000
    manifest={
        "dataset":case["name"],"video":str(mp4),"csv":str(csv_path),
        "frames_total":int(len(case["frames"])),"valid_rows":int(case["valid"].sum()),
        "matched_source_frame_range":[int(case["frames"][case["valid"]][0]),int(case["frames"][case["valid"]][-1])],
        "fps":float(case["source_fps"]),"source_fps":float(case["source_fps"]),"video_codec":"H.264/libx264","pixel_format":"yuv420p","faststart":True,"source_rotation":case["source_rotation"],"resolution":[w,h],"comparison":"side-by-side: original RGB on left; fixed, orthographic XY/XZ/YZ projections in common metric R1 fixture coordinates on right",
        "rgb_reprojection":False,"stage0_color":"black, 10 px underneath red","optimized_color":"solid red, 5 px",
        "center_definition":"R1 pad center, not anatomical wrist","stage0_source":case["native_ref"],
        "optimized_source":case["red_ref"],"source_rgb":case["source_ref"],
        "view_note":case["support"],"stage0_description":case["stage0_description"],
        "center_difference_mm":{"median":float(np.median(valid_delta)),"p95":float(np.quantile(valid_delta,.95)),"max":float(np.max(valid_delta))},
        "invalid_rows_source_frames":[int(x) for x in case["frames"][~case["valid"]]],
        "trajectory_note":"The black path is drawn first at greater width, then the red path. Coincident centers remain visible as a black outline; no offset is added."
    }
    mpath=OUT/(case["kind"]+"_pad_trajectory_provenance.json")
    mpath.write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"video":str(mp4),"csv":str(csv_path),"manifest":str(mpath),
                      "frames":len(case["frames"]),"valid":int(case["valid"].sum()),
                      "frame_range":manifest["matched_source_frame_range"],
                      "delta_mm":manifest["center_difference_mm"]},indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=["hot3d","hoi4d"])
    args=parser.parse_args()
    render(hot3d_case() if args.case=="hot3d" else hoi4d_case())

if __name__=="__main__": main()

