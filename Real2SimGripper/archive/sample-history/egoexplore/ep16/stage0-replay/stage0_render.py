#!/usr/bin/env python3
"""Source-indexed kinematic Stage 0 preview for the RAS scene and SAM3D bottle."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation
import sapien.core as sapien

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
from cb_large_range_sim import _build_scene, bp, rg

def pose(T):
    return sapien.Pose(p=T[:3, 3], q=Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]])

def base_pose(x, y, yaw):
    return sapien.Pose(p=[x, y, 0.0], q=[np.cos(yaw/2), 0.0, 0.0, np.sin(yaw/2)])

def read_inputs(trace_path, cloud_path):
    with np.load(trace_path, allow_pickle=False) as z:
        t={k:z[k] for k in z.files}
    required=("src_frames","video_fps","playback_fps","base_se2","T_world_pad",
              "grip","T_world_object","object_visible")
    missing=[k for k in required if k not in t]
    if missing: raise ValueError(f"trace missing {missing}")
    n=len(t["src_frames"])
    if n<1 or not np.isfinite(t["src_frames"]).all() or np.any(np.diff(t["src_frames"])<=0):
        raise ValueError("src_frames must be nonempty, finite, and strictly increasing")
    for k,shape in (("base_se2",(n,3)),("T_world_pad",(n,4,4)),("grip",(n,2)),
                    ("T_world_object",(n,4,4)),("object_visible",(n,))):
        if t[k].shape!=shape: raise ValueError(f"{k} shape {t[k].shape}, expected {shape}")
    if not np.isfinite(float(t["video_fps"])) or not np.isfinite(float(t["playback_fps"])) or min(float(t["video_fps"]),float(t["playback_fps"]))<=0:
        raise ValueError("video_fps and playback_fps must be positive")
    if not all(np.isfinite(t[k]).all() for k in ("base_se2","T_world_pad","grip","T_world_object")):
        raise ValueError("trace contains non-finite pose or grip values")
    if np.any(t["grip"]<0) or np.any(t["grip"]>0.05):
        raise ValueError("physical finger positions must be in [0, 0.05] metres")
    with np.load(cloud_path,allow_pickle=False) as z:
        xyz=np.asarray(z["xyz"],np.float32); rgb=np.asarray(z["rgb"])
    if xyz.ndim!=2 or xyz.shape[1]!=3 or rgb.shape!=xyz.shape or not np.isfinite(xyz).all():
        raise ValueError("scene_points.npz needs finite xyz and matching rgb arrays")
    rgb=np.asarray(rgb,np.float32)
    if rgb.max(initial=0)>1: rgb/=255.0
    return t,xyz,rgb

def add_point_cloud(scene, xyz, rgb):
    cloud=sapien.render.RenderPointCloudComponent()
    cloud.set_vertices(np.ascontiguousarray(xyz,dtype=np.float32))
    colors=np.column_stack((rgb,np.ones(len(rgb),np.float32)))
    cloud.set_attribute("color",np.ascontiguousarray(colors,dtype=np.float32))
    cloud.set_attribute("scale",np.full((len(xyz),1),0.0225,np.float32))
    entity=sapien.Entity()
    entity.set_name("ras_scene_points")
    entity.add_component(cloud)
    scene.add_entity(entity)
    return cloud

def add_bottle(scene, path):
    builder=scene.create_actor_builder()
    builder.add_visual_from_file(str(path))
    actor=builder.build_kinematic(name="sam3d_bottle")
    return actor

def hide_object(actor, visible):
    for component in actor.get_components():
        if hasattr(component,"visibility"):
            component.visibility=1.0 if visible else 0.0

def frame_rgb(cap, frame_id, current):
    while current[0] <= frame_id:
        ok,bgr=cap.read()
        if not ok: raise RuntimeError(f"source video ended before frame {frame_id}")
        selected=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB) if current[0]==frame_id else None
        current[0]+=1
        if selected is not None: return selected
    raise ValueError(f"requested source frame {frame_id} was skipped")

def camera(scene,name,target,eye,width=480,height=360,fov=55):
    cam=scene.add_camera(name,width,height,np.deg2rad(fov),0.02,100.0)
    cam.entity.set_pose(rg.look_at_pose(eye,target))
    return cam

def label(img,text,xy=(12,28),scale=.7):
    cv2.putText(img,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),2,cv2.LINE_AA)
    return img

def tile_label(img,text):
    cv2.rectangle(img,(0,0),(img.shape[1],38),(24,24,24),-1)
    return label(img,text,(12,27),.55)

def build_joint_indices(robot):
    names={j.get_name():i for i,j in enumerate(robot.get_active_joints())}
    arm=[names[f"right_arm_joint{i}"] for i in range(1,7)]
    torso=[names[f"torso_joint{i}"] for i in range(1,5)]
    fingers=[names[f"right_gripper_finger_joint{i}"] for i in (1,2)]
    left=[names[f"left_arm_joint{i}"] for i in range(1,7)]
    return arm,torso,fingers,left

def solve_arm(robot, selected, target, seed, neutral, limits):
    def candidate(initial):
        q=bp.limit_aware_resolve(robot,"right",selected,initial,limits[:,0],limits[:,1],
                                 w_pos=20.,w_ori=1.,target=target,seed=initial)
        p,R=bp._gripper_pad_fk(robot,"right",selected,q)
        pos_m=float(np.linalg.norm(p-target[0]))
        angle_rad=float(np.arccos(np.clip((np.trace(target[1].T@R)-1)/2,-1,1)))
        score=pos_m+.022*angle_rad+.005*float(np.linalg.norm(q-seed))
        return q,pos_m,angle_rad,score
    result=candidate(seed)
    source="sequential"
    if result[1]>.030 or result[2]>.5:
        fallback=candidate(neutral)
        if fallback[3]<result[3]:
            result=fallback
            source="neutral_fallback"
    return (*result[:3],source)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace",type=Path,required=True)
    ap.add_argument("--scene-points",type=Path,required=True)
    ap.add_argument("--object-mesh",type=Path,required=True)
    ap.add_argument("--video",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--max-frames",type=int,default=0,help="diagnostic prefix only; 0 renders all trace rows")
    a=ap.parse_args()
    t,xyz,rgb=read_inputs(a.trace,a.scene_points)
    n=len(t["src_frames"]) if a.max_frames<=0 else min(len(t["src_frames"]),a.max_frames)
    a.out.mkdir(parents=True,exist_ok=True)
    scene,robot=_build_scene()
    cloud=add_point_cloud(scene,xyz,rgb)
    bottle=add_bottle(scene,a.object_mesh)
    arm,torso,fingers,left=build_joint_indices(robot)
    selected=arm+torso
    joints=robot.get_active_joints()
    q=robot.get_qpos()
    q[left]=rg.R1_LEFT_START
    q[arm]=rg.R1_RIGHT_PARK
    q[torso]=0.0
    q[fingers]=0.045
    robot.set_qpos(q)
    limits=np.vstack((bp._limits("right"),[joints[i].get_limits()[0] for i in torso]))
    limits[6:,0]=np.maximum(limits[6:,0],-.25)
    limits[6:,1]=np.minimum(limits[6:,1],.25)
    neutral=np.r_[np.asarray(rg.R1_RIGHT_PARK,dtype=float),np.zeros(4)]
    seed=neutral.copy()
    link=robot.find_link_by_name("right_gripper_link")
    target_points=np.vstack((xyz[:,:2],t["base_se2"][:n,:2],t["T_world_object"][:n,:2,3]))
    center=np.median(target_points,axis=0)
    zlo=float(np.quantile(xyz[:,2],.02)); zhi=float(np.quantile(xyz[:,2],.98))
    focus=np.array([center[0],center[1],np.clip((zlo+zhi)/2,0.5,1.5)])
    span=max(float(np.quantile(xyz[:,0],.98)-np.quantile(xyz[:,0],.02)),
             float(np.quantile(xyz[:,1],.98)-np.quantile(xyz[:,1],.02)),
             float(np.ptp(t["base_se2"][:n,0])),float(np.ptp(t["base_se2"][:n,1])),2.0)
    dist=max(2.3,span*1.35)
    front=camera(scene,"world_front",focus,focus+[-dist,-dist,dist*.55],fov=55)
    side=camera(scene,"side",focus,focus+[2.4,-2.8,1.0],fov=55)
    overhead=camera(scene,"overhead",focus,focus+[.03,-.10,dist*1.5],fov=55)
    wrist=camera(scene,"wrist",focus,focus+[0.,-dist,dist*.3],fov=88)
    camera_to_gripper=rg.look_at_pose([.005,-.095,.085],[rg.PAD_FWD,0.,-.012]).to_transformation_matrix()
    cap=cv2.VideoCapture(str(a.video))
    if not cap.isOpened(): raise RuntimeError(f"cannot open source video: {a.video}")
    source_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if int(t["src_frames"][n-1])>=source_count: raise ValueError("trace source frame outside video")
    current=[0]
    fps=float(t["playback_fps"])
    errors=[]
    fallback_frames=[]
    depth_anchors=set(map(int,t.get("object_depth_anchors",[])))
    hand_observed=t.get("hand_observed",np.zeros(len(t["src_frames"]),bool))
    object_observed=t.get("object_observed",np.zeros(len(t["src_frames"]),bool))
    csv_path=a.out/"stage0_frame_errors.csv"
    composite_path=a.out/"stage0_replay.mp4"; wrist_path=a.out/"stage0_wrist.mp4"
    views=(front,side,overhead,wrist)
    with csv_path.open("w",newline="") as stream, \
         imageio.get_writer(composite_path,fps=fps,macro_block_size=8) as combined, \
         imageio.get_writer(wrist_path,fps=fps,macro_block_size=8) as wrist_writer:
        writer=csv.writer(stream)
        writer.writerow(["source_frame","pad_position_error_mm","pad_orientation_error_deg",
                         *[f"right_arm_joint_{i}_rad" for i in range(1,7)],
                         *[f"torso_joint_{i}_rad" for i in range(1,5)],
                         "ik_seed_source","hand_observed","object_visible","object_observed","object_depth_anchor"])
        for k in range(n):
            src=int(t["src_frames"][k])
            source=frame_rgb(cap,src,current)
            robot.set_root_pose(base_pose(*map(float,t["base_se2"][k])))
            target=(t["T_world_pad"][k,:3,3],t["T_world_pad"][k,:3,:3])
            seed,pos_m,angle_rad,seed_source=solve_arm(robot,selected,target,seed,neutral,limits)
            q=robot.get_qpos()
            q[selected]=seed; q[fingers]=t["grip"][k]
            robot.set_qpos(q)
            actual=bp._gripper_pad_fk(robot,"right",selected,seed)
            pos_mm=float(np.linalg.norm(actual[0]-target[0])*1000)
            c=np.clip((np.trace(target[1].T@actual[1])-1)/2,-1,1)
            ori_deg=float(np.degrees(np.arccos(c)))
            errors.append([src,pos_mm,ori_deg])
            if seed_source!="sequential": fallback_frames.append(src)
            writer.writerow([src,pos_mm,ori_deg,*seed.tolist(),seed_source,bool(hand_observed[k]),
                             bool(t["object_visible"][k]),bool(object_observed[k]),src in depth_anchors])
            bottle.set_pose(pose(t["T_world_object"][k]))
            side_target=(actual[0]+t["T_world_object"][k,:3,3])/2
            side_eye=side_target+np.array([1.5,-1.5,.7])
            side.entity.set_pose(rg.look_at_pose(side_eye,side_target))
            hide_object(bottle,bool(t["object_visible"][k]))
            hand=link.get_entity_pose().to_transformation_matrix()
            wrist.entity.set_pose(sapien.Pose(hand@camera_to_gripper))
            scene.update_render()
            images=[]
            for cam in views:
                if cam is side: cloud.disable()
                cam.take_picture()
                im=np.uint8(255*np.clip(cam.get_picture("Color")[:,:,:3],0,1))
                images.append(im)
                if cam is side: cloud.enable()
            wrist_writer.append_data(tile_label(images[3].copy(),f"Wrist | source F{src:04d}"))
            src_panel=cv2.resize(source,(640,360),interpolation=cv2.INTER_AREA)
            canvas=np.zeros((720,1600,3),np.uint8)
            canvas[:,:,:]=25
            label(canvas,"Stage 0 kinematic replay", (16,30), .75)
            label(canvas,"RAS point cloud + SAM3D bottle", (16,60), .55)
            label(canvas,f"Source F{src:04d} | t={src/float(t['video_fps']):.2f}s", (16,95), .48)
            canvas[180:540,0:640]=src_panel
            canvas[0:360,640:1120]=tile_label(images[0].copy(),"World / front")
            canvas[0:360,1120:1600]=tile_label(images[1].copy(),"Side / detail; cloud hidden")
            canvas[360:720,640:1120]=tile_label(images[2].copy(),"Overhead")
            canvas[360:720,1120:1600]=tile_label(images[3].copy(),"Wrist")
            combined.append_data(canvas)
    cap.release()
    e=np.asarray(errors)
    report={"mode":"kinematic_only","frames_rendered":n,"frames_requested":len(t["src_frames"]),
      "source_frame_first_last":[int(t["src_frames"][0]),int(t["src_frames"][n-1])],
      "playback_fps":fps,"source_frames_are_exact":True,
      "ik_solver":"sequential fixed-base 6-arm+4-torso R1 limit_aware_resolve; w_pos=20,w_ori=1; neutral-seed fallback above 30mm or 0.5rad residual",
      "ik_neutral_fallback_frames":fallback_frames,
      "pad_fk_position_error_mm":{"median":float(np.median(e[:,1])),"p95":float(np.quantile(e[:,1],.95)),"max":float(e[:,1].max())},
      "pad_fk_orientation_error_deg":{"median":float(np.median(e[:,2])),"p95":float(np.quantile(e[:,2],.95)),"max":float(e[:,2].max())},
      "hand_observed_rows":int(np.asarray(hand_observed[:n],bool).sum()),
      "object_visible_rows":int(np.asarray(t["object_visible"][:n],bool).sum()),
      "object_observed_rows":int(np.asarray(object_observed[:n],bool).sum()),
      "object_depth_anchor_frames":sorted(depth_anchors),
      "per_frame_csv":str(csv_path.resolve()),
      "composite":str(composite_path.resolve()),"wrist":str(wrist_path.resolve()),
      "trace":str(a.trace.resolve()),"scene_points":str(a.scene_points.resolve()),"object_mesh":str(a.object_mesh.resolve())}
    (a.out/"stage0_render_metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
