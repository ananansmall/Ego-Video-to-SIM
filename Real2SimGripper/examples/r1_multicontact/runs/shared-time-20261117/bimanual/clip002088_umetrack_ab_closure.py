import json, os, tarfile
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.signal import savgol_filter

ROOT="/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/shared-time-20261117/bimanual"
CLIP="/cto_studio/linzhengan/dataset/hot3d/train_aria/clip-002088.tar"
UID="117658302265452"

# Transform convention follows HOT3D T_world_from_object and MANO wrist_xform rows.
def T_from_qt(q,t):
    T=np.eye(4); T[:3,:3]=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix(); T[:3,3]=t; return T

def T_from_rotvec6(v):
    T=np.eye(4); T[:3,:3]=Rotation.from_rotvec(v[:3]).as_matrix(); T[:3,3]=v[3:]; return T

def rotvec_track(Ts):
    R=Rotation.from_matrix(Ts[:,:3,:3]); return (R[0].inv()*R).as_rotvec()

def smooth_pose(Ts):
    # Mild 5-sample quadratic Savitzky-Golay filter; rotation is filtered in the
    # local tangent space of the first orientation, then mapped back to SO(3).
    p=savgol_filter(Ts[:,:3,3],5,2,axis=0,mode="interp")
    R=Rotation.from_matrix(Ts[:,:3,:3]); rv=(R[0].inv()*R).as_rotvec()
    rv_s=savgol_filter(rv,5,2,axis=0,mode="interp")
    r_s=R[0]*Rotation.from_rotvec(rv_s)
    out=np.repeat(np.eye(4)[None],len(Ts),axis=0); out[:,:3,3]=p; out[:,:3,:3]=r_s.as_matrix(); return out

def stats(v): return {"mean":float(np.mean(v)),"rms":float(np.sqrt(np.mean(np.square(v)))),"p95":float(np.percentile(v,95)),"max":float(np.max(v))}

def deriv_metrics(Ts,t):
    p=Ts[:,:3,3]; rv=rotvec_track(Ts)
    v=np.gradient(p,t,axis=0,edge_order=2); a=np.gradient(v,t,axis=0,edge_order=2); j=np.gradient(a,t,axis=0,edge_order=2)
    w=np.gradient(rv,t,axis=0,edge_order=2); alpha=np.gradient(w,t,axis=0,edge_order=2); jerk=np.gradient(alpha,t,axis=0,edge_order=2)
    return {"linear_accel_m_s2":stats(np.linalg.norm(a,axis=1)),"linear_jerk_m_s3":stats(np.linalg.norm(j,axis=1)),"angular_accel_rad_s2":stats(np.linalg.norm(alpha,axis=1)),"angular_jerk_rad_s3":stats(np.linalg.norm(jerk,axis=1))}

def pose_error(T_ref,T_est):
    dp=np.linalg.norm(T_est[:,:3,3]-T_ref[:,:3,3],axis=1)
    dr=np.rad2deg((Rotation.from_matrix(T_ref[:,:3,:3]).inv()*Rotation.from_matrix(T_est[:,:3,:3])).magnitude())
    return {"translation_m":stats(dp),"rotation_deg":stats(dr)}

def closure(Tl,Tr): return np.linalg.inv(Tl)@Tr

def closure_drift(Tls,Trs):
    cs=np.array([closure(l,r) for l,r in zip(Tls,Trs)])
    dtrans=np.linalg.norm(cs[:,:3,3]-cs[0,:3,3],axis=1)
    drot=np.rad2deg((Rotation.from_matrix(cs[0,:3,:3]).inv()*Rotation.from_matrix(cs[:,:3,:3])).magnitude())
    return {"translation_drift_from_frame0_m":stats(dtrans),"rotation_drift_from_frame0_deg":stats(drot),"closure_translation_m_range":stats(np.linalg.norm(cs[:,:3,3],axis=1)),"closure_rotation_deg_range":stats(np.rad2deg(Rotation.from_matrix(cs[:,:3,:3]).magnitude()))}

with tarfile.open(CLIP) as tar:
    raw_t=[]; raw_o=[]; raw_h={"left":[],"right":[]}; camera_vis=[]; uid_seen=set()
    for i in range(20):
        key=f"{i:06d}"; info=json.load(tar.extractfile(key+".info.json")); hands=json.load(tar.extractfile(key+".hands.json")); objects=json.load(tar.extractfile(key+".objects.json"))
        assert "left" in hands and "right" in hands, f"missing side at frame {i}"
        obj=next(x for xs in objects.values() for x in xs if int(x["object_bop_id"])==8)
        uid_seen.add(str(obj["object_uid"]))
        raw_t.append(info["ref_timestamp_ns"])
        raw_o.append(T_from_qt(obj["T_world_from_object"]["quaternion_wxyz"],obj["T_world_from_object"]["translation_xyz"]))
        vis={"frame":i,"object_uid":str(obj["object_uid"]),"object":obj.get("visibilities_modeled",{}),"left":hands["left"].get("visibilities_modeled",{}),"right":hands["right"].get("visibilities_modeled",{})}
        camera_vis.append(vis)
        for side in ("left","right"):
            pose=hands[side]["umetrack_pose"]["T_world_from_wrist"]
            raw_h[side].append(T_from_qt(pose["quaternion_wxyz"],pose["translation_xyz"]))
    assert uid_seen=={UID}, uid_seen
raw_t=np.asarray(raw_t,dtype=np.int64); t=(raw_t-raw_t[0])*1e-9
assert np.all(np.diff(t)>0)
raw_o=np.array(raw_o); raw_h={s:np.array(v) for s,v in raw_h.items()}
# Common physical-time grid; source poses are interpolated but raw frame records stay untouched.
t_grid=np.linspace(t[0],t[-1],20)
phase=(t-t[0])/(t[-1]-t[0]); phase_grid=np.linspace(0,1,20)
def interpolate(Ts):
    pos=np.column_stack([np.interp(t_grid,t,Ts[:,j,3]) for j in range(3)])
    rot=Slerp(t,Rotation.from_matrix(Ts[:,:3,:3]))(t_grid).as_matrix()
    out=np.repeat(np.eye(4)[None],len(t_grid),axis=0); out[:,:3,3]=pos; out[:,:3,:3]=rot; return out
raw_grid={s:interpolate(v) for s,v in raw_h.items()}; object_grid=interpolate(raw_o)
# A: independently smooth each wrist's world trajectory.
A={s:smooth_pose(v) for s,v in raw_grid.items()}
# B: smooth mug world pose; hold each wrist's observed frame-0 mug-relative transform fixed.
object_smooth=smooth_pose(object_grid)
anchors={s:np.linalg.inv(raw_o[0])@raw_h[s][0] for s in ("left","right")}
B={s:np.array([obj@anchors[s] for obj in object_smooth]) for s in ("left","right")}
# For closure comparison express wrists in the raw mug frame on the same grid (A/raw),
# while B uses its constant mug-relative anchors by construction.
obj_inv=np.linalg.inv(object_grid)
A_obj={s:np.array([obj_inv[k]@A[s][k] for k in range(len(t_grid))]) for s in ("left","right")}
raw_obj={s:np.array([obj_inv[k]@raw_grid[s][k] for k in range(len(t_grid))]) for s in ("left","right")}
B_obj={s:np.repeat(anchors[s][None],len(t_grid),axis=0) for s in ("left","right")}
models={"raw":raw_grid,"A_independent_wrist_smoothing":A,"B_smoothed_mug_fixed_anchors":B}
metrics={}
for name,trs in models.items():
    metrics[name]={"left_pose_deviation_vs_raw":pose_error(raw_grid["left"],trs["left"]),"right_pose_deviation_vs_raw":pose_error(raw_grid["right"],trs["right"]),
        "left_dynamics":deriv_metrics(trs["left"],t_grid),"right_dynamics":deriv_metrics(trs["right"],t_grid)}
metrics["raw"]["closure_drift_object_frame"]=closure_drift(raw_obj["left"],raw_obj["right"])
metrics["A_independent_wrist_smoothing"]["closure_drift_object_frame"]=closure_drift(A_obj["left"],A_obj["right"])
metrics["B_smoothed_mug_fixed_anchors"]["closure_drift_object_frame"]=closure_drift(B_obj["left"],B_obj["right"])
# Preserve original source transforms and all source camera visibilities for frames 0-19.
source_frames=[]
for i in range(20):
    source_frames.append({"frame":i,"timestamp_ns":int(raw_t[i]),"T_world_from_object":raw_o[i].tolist(),"T_world_from_left_wrist":raw_h["left"][i].tolist(),"T_world_from_right_wrist":raw_h["right"][i].tolist(),"camera_visibility_modeled":camera_vis[i]})
out={"source_clip":"clip-002088","source_sequence":"P0003_743d3087","wrist_transform_source":"hands[side].umetrack_pose.T_world_from_wrist (direct source pose row)","source_tar":"/cto_studio/linzhengan/dataset/hot3d/train_aria/clip-002088.tar","source_tar_sha256":"3beb3b6892b9735d81ea68fa468abf575bbfbea99873d7f22c637e0c4b9a31e5","object":{"id":8,"name":"mug_patterned","uid":UID},"window_frames":[0,19],"source_contact_label":"none; geometry and visual evidence are separate from dataset contact annotations","common_grid":{"samples":20,"start_seconds":0.0,"end_seconds":float(t[-1]),"timestamps_seconds_from_start":t_grid.tolist(),"source_timestamps_ns":raw_t.tolist()},"smoothing":{"filter":"Savitzky-Golay window 5, polynomial order 2","rotation":"filter rotation vectors in tangent space relative to first orientation, reconstruct on SO(3)","A":"filter each left/right world wrist trajectory independently","B":"filter mug world trajectory; derive both wrists from fixed frame-0 T_object_from_wrist anchors","B_closure":"constant by construction; not evidence that observed anchors are stationary"},"closure_definition":"Object-frame relative wrist transform inv(T_object_from_left_wrist) @ T_object_from_right_wrist; drift measured against frame-0 closure.","metrics":metrics,"raw_source_frames":source_frames,"interpretation":"A/B are analysis-only smoothing comparisons; no source trajectory is modified. B's zero closure drift is imposed by the fixed anchors. Source montage visual interpretation: left hand grips the mug side; right hand touches the opposite/lower cup wall; posture changes across frames 0, 13, and 18."}
with open(ROOT+"/clip002088_umetrack_ab_closure.json","w") as f: json.dump(out,f,indent=2)
print(json.dumps({"window_s":float(t[-1]),"raw_closure":metrics["raw"]["closure_drift_object_frame"],"A_closure":metrics["A_independent_wrist_smoothing"]["closure_drift_object_frame"],"B_closure":metrics["B_smoothed_mug_fixed_anchors"]["closure_drift_object_frame"],"A_pose_dev":{s:metrics["A_independent_wrist_smoothing"][s+"_pose_deviation_vs_raw"] for s in ("left","right")},"B_pose_dev":{s:metrics["B_smoothed_mug_fixed_anchors"][s+"_pose_deviation_vs_raw"] for s in ("left","right")}},indent=2))
