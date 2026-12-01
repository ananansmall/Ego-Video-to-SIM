import json, os, tarfile
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, Slerp

ROOT = "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/shared-time-20261117/bimanual"
CLIP = "/cto_studio/linzhengan/dataset/hot3d/train_aria/clip-002088.tar"
CAMERAS = ["1201-1", "1201-2", "214-1"]
FRAMES = [0, 13, 18]

def make_T(q, t):
    T=np.eye(4); T[:3,:3]=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix(); T[:3,3]=t; return T

def stats(a):
    return {"mean":float(np.mean(a)),"median":float(np.median(a)),"p95":float(np.percentile(a,95)),"max":float(np.max(a))}

with tarfile.open(CLIP) as tar:
    ts=[]; tracks={"left":[],"right":[]}; frames=[]
    for i in range(20):
        key=f"{i:06d}"; info=json.load(tar.extractfile(f"{key}.info.json")); hands=json.load(tar.extractfile(f"{key}.hands.json")); objects=json.load(tar.extractfile(f"{key}.objects.json"))
        obj=next(x for values in objects.values() for x in values if int(x["object_bop_id"])==8)
        T_wo=make_T(obj["T_world_from_object"]["quaternion_wxyz"],obj["T_world_from_object"]["translation_xyz"])
        ts.append(info["ref_timestamp_ns"]*1e-9)
        row={"frame":i,"timestamp_ns":info["ref_timestamp_ns"],"object_id":8,"object_uid":obj["object_uid"]}
        for side in ("left","right"):
            p=hands[side]["mano_pose"]["wrist_xform"]
            T_wh=np.eye(4); T_wh[:3,:3]=Rotation.from_rotvec(p[:3]).as_matrix(); T_wh[:3,3]=p[3:]
            T_oh=np.linalg.inv(T_wo)@T_wh
            tracks[side].append(T_oh)
            row[side+"_T_object_from_wrist"]={"translation_m":T_oh[:3,3].tolist(),"rotation_quaternion_xyzw":Rotation.from_matrix(T_oh[:3,:3]).as_quat().tolist()}
        closure=np.linalg.inv(tracks["left"][-1])@tracks["right"][-1]
        row["left_to_right_closure"]={"translation_m":float(np.linalg.norm(closure[:3,3])),"rotation_deg":float(np.rad2deg(Rotation.from_matrix(closure[:3,:3]).magnitude()))}
        frames.append(row)
    ts=np.asarray(ts); phase=(ts-ts[0])/(ts[-1]-ts[0]); phase_grid=np.linspace(0,1,len(ts))
    metrics={}
    for basis, x in (("raw_seconds",ts),("shared_progress_0_1",phase_grid)):
        closure_t=[]; closure_r=[]; derivative={}
        for side in ("left","right"):
            Tlist=tracks[side]
            if basis=="shared_progress_0_1":
                # Both wrists are sampled at the same normalized source-time progress.
                interp_t=np.interp(phase_grid,phase,Tlist[:][:, :3,3]) if False else np.column_stack([np.interp(phase_grid,phase,np.array(Tlist)[:,j,3]) for j in range(3)])
                rots=Rotation.from_matrix(np.array(Tlist)[:,:3,:3]); interp_r=Slerp(phase,rots)(phase_grid)
                pos=interp_t; rotvec=interp_r.as_rotvec()
            else:
                pos=np.array(Tlist)[:,:3,3]; rotvec=Rotation.from_matrix(np.array(Tlist)[:,:3,:3]).as_rotvec()
            v=np.gradient(pos,x,axis=0,edge_order=2); a=np.gradient(v,x,axis=0,edge_order=2); j=np.gradient(a,x,axis=0,edge_order=2)
            av=np.gradient(rotvec,x,axis=0,edge_order=2); aa=np.gradient(av,x,axis=0,edge_order=2); aj=np.gradient(aa,x,axis=0,edge_order=2)
            derivative[side]={"linear_speed_m_per_unit":stats(np.linalg.norm(v,axis=1)),"linear_accel_m_per_unit2":stats(np.linalg.norm(a,axis=1)),"linear_jerk_m_per_unit3":stats(np.linalg.norm(j,axis=1)),"rotvec_rate_rad_per_unit":stats(np.linalg.norm(av,axis=1)),"rotvec_accel_rad_per_unit2":stats(np.linalg.norm(aa,axis=1)),"rotvec_jerk_rad_per_unit3":stats(np.linalg.norm(aj,axis=1))}
        pair={}
        for side in ("left","right"):
            Tlist=np.array(tracks[side])
            if basis=="shared_progress_0_1":
                pos=np.column_stack([np.interp(phase_grid,phase,Tlist[:,j,3]) for j in range(3)])
                rot=Slerp(phase,Rotation.from_matrix(Tlist[:,:3,:3]))(phase_grid).as_matrix()
                Tinterp=np.repeat(np.eye(4)[None],len(phase_grid),axis=0)
                Tinterp[:,:3,:3]=rot; Tinterp[:,:3,3]=pos; pair[side]=Tinterp
            else:
                pair[side]=Tlist
        for i in range(len(x)):
            c=np.linalg.inv(pair["left"][i])@pair["right"][i]
            closure_t.append(np.linalg.norm(c[:3,3])); closure_r.append(np.rad2deg(Rotation.from_matrix(c[:3,:3]).magnitude()))
        metrics[basis]={"closure_translation_m":stats(np.asarray(closure_t)),"closure_rotation_deg":stats(np.asarray(closure_r)),"derivatives":derivative}
    out={"source_clip":"clip-002088","source_tar_sha256":"3beb3b6892b9735d81ea68fa468abf575bbfbea99873d7f22c637e0c4b9a31e5","sequence_id":"P0003_743d3087","object_id":8,"object_name":"mug_patterned","window_frames":[0,19],"window_count":20,"raw_source_timestamps_ns":[int(t*1e9) for t in ts],"shared_progress_definition":"normalized source timestamp, linearly/spherically interpolated onto 20 common phase samples; source trajectories not retimed or modified","closure_definition":"T_object_from_left_wrist^-1 * T_object_from_right_wrist; translation norm and rotation angle in degrees","derivative_definition":"finite differences of object-frame wrist translation and rotation-vector coordinates; raw per seconds, common phase per normalized progress unit","metrics":metrics,"frames":frames,"interpretation":"Kinematic summaries of the observed synchronized wrist trajectories in the mug frame; not a task-level closure target or contact label."}
    with open(ROOT+"/clip002088_shared_progress_se3.json","w") as f: json.dump(out,f,indent=2)
    # Original RGB/gray source frames only, 3 selected frames x all 3 camera streams.
    cell_w,cell_h=360,300; label_h=24; sheet=Image.new("RGB",(cell_w*3,(cell_h+label_h)*3),(32,32,32)); draw=ImageDraw.Draw(sheet)
    for ri,frame in enumerate(FRAMES):
        for ci,cam in enumerate(CAMERAS):
            name=f"{frame:06d}.image_{cam}.jpg"; image=Image.open(tar.extractfile(name)).convert("RGB")
            image.thumbnail((cell_w,cell_h))
            x=ci*cell_w+(cell_w-image.width)//2; y=ri*(cell_h+label_h)+label_h+(cell_h-image.height)//2
            sheet.paste(image,(x,y)); draw.text((ci*cell_w+6,ri*(cell_h+label_h)+5),f"frame {frame}  camera {cam}",fill=(255,255,255))
    sheet.save(ROOT+"/clip002088_source_montage.jpg",quality=92)
print("wrote SE3 diagnostics and 3x3 original-source montage")
