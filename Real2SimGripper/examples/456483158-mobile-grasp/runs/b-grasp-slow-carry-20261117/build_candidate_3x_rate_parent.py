#!/usr/bin/env python3
import hashlib, json, shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
OLD=ROOT/"examples/456483158-mobile-grasp/runs/f75-source-ab-20261117"
B=OLD/"candidates/B_source_local"
FROZEN=OLD/"baseline/frozen"
RUN=ROOT/"examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117"
PKG=RUN/"candidate_3x_rate_parent/package"
FPS=30.0
RATE=1/3
ACQUIRE=82.0
BLEND_END=90.0
RELEASE_SOURCE=245.0
WITHDRAW_END=255.0
N_SOURCE=300

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def smooth(u):
    u=np.clip(u,0.,1.)
    return u*u*(3.-2.*u)

def pose_interp(p, times):
    p=np.asarray(p,float)
    lo=np.floor(times).astype(int)
    hi=np.minimum(lo+1,len(p)-1)
    a=(times-lo).astype(float)
    out=np.repeat(np.eye(4)[None],len(times),axis=0)
    for i,(l,h,u) in enumerate(zip(lo,hi,a)):
        out[i,:3,3]=(1-u)*p[l,:3,3]+u*p[h,:3,3]
        if l==h or u<=0:
            out[i,:3,:3]=p[l,:3,:3]
        elif u>=1:
            out[i,:3,:3]=p[h,:3,:3]
        else:
            out[i,:3,:3]=Slerp([0.,1.],Rotation.from_matrix(
                np.stack((p[l,:3,:3],p[h,:3,:3]))))([u]).as_matrix()[0]
    return out

def pose_blend(a,b,w):
    out=np.empty_like(a)
    for i,u in enumerate(w):
        out[i,:3,3]=(1-u)*a[i,:3,3]+u*b[i,:3,3]
        if u<=0: out[i,:3,:3]=a[i,:3,:3]
        elif u>=1: out[i,:3,:3]=b[i,:3,:3]
        else: out[i,:3,:3]=Slerp([0.,1.],Rotation.from_matrix(
            np.stack((a[i,:3,:3],b[i,:3,:3]))))([u]).as_matrix()[0]
        out[i,3]=[0.,0.,0.,1.]
    return out

def sample_array(a,times):
    a=np.asarray(a)
    if a.ndim==0 or len(a)!=N_SOURCE:
        return a.copy()
    if a.ndim==3 and a.shape[1:]==(4,4):
        return pose_interp(a,times)
    if a.ndim==3 and a.shape[1:]==(3,3):
        r=Rotation.from_matrix(a)
        out=np.empty((len(times),3,3),float)
        lo=np.floor(times).astype(int); hi=np.minimum(lo+1,N_SOURCE-1); u=times-lo
        for i,(l,h,v) in enumerate(zip(lo,hi,u)):
            if l==h or v<=0: out[i]=a[l]
            elif v>=1: out[i]=a[h]
            else: out[i]=Slerp([0.,1.],Rotation.from_matrix(np.stack((a[l],a[h]))))([v]).as_matrix()[0]
        return out
    lo=np.floor(times).astype(int); hi=np.minimum(lo+1,N_SOURCE-1); u=times-lo
    if a.dtype.kind in "biu":
        return a[lo].copy()
    shape=(len(times),)+(1,)*(a.ndim-1)
    return a[lo]*(1-u.reshape(shape))+a[hi]*u.reshape(shape)

def row_for_source(frame):
    if frame<=81:
        return int(frame)
    return int(round(ACQUIRE+(frame-ACQUIRE)/RATE))

if PKG.exists():
    raise SystemExit(f"Refusing to overwrite {PKG}")
PKG.parent.mkdir(parents=True,exist_ok=True)
shutil.copytree(B/"refined",PKG)
with np.load(B/"refined/paired_targets.npz",allow_pickle=True) as z:
    original={k:z[k].copy() for k in z.files}
with np.load(B/"refined_replay/exec_trace.npz") as z:
    B_actual_pad=z["actual_pad"].copy()
    B_actual_box=z["actual_object"].copy()
    b_trace_sha=sha(B/"refined_replay/exec_trace.npz")
with np.load(FROZEN/"refined/paired_targets.npz") as z:
    frozen_pair={k:z[k].copy() for k in z.files}
with np.load(FROZEN/"refined_replay/exec_trace.npz") as z:
    guide_box=z["actual_object"].copy()
    guide_withdraw_pad=z["target_pad"].copy()
    guide_grip=z["finger_joint_targets"].copy()
    guide_trace_sha=sha(FROZEN/"refined_replay/exec_trace.npz")

# Preserve exactly 82 B source samples at 30 Hz; then sample source time every 1/3 frame.
source_times=np.r_[np.arange(82,dtype=float),82.+RATE*np.arange(652,dtype=float)]
n=len(source_times)
if n!=734 or not np.all(np.diff(source_times)>0) or source_times[-1]!=299.:
    raise SystemExit("Unexpected 3x source-time grid")
rows=np.arange(n,dtype=int)
data={}
for key,a in original.items():
    if key=="src_frames":
        data[key]=rows
    elif key=="source_time_frames":
        continue
    else:
        data[key]=sample_array(a,source_times)
        if np.ndim(a)>0 and len(a)==N_SOURCE and key not in ("src_frames",):
            data[key][:82]=a[:82]
data["source_time_frames"]=source_times.copy()
data["src_frames"]=rows

# The held transform is measured from the successful B acquisition at source F82.
lock=np.linalg.inv(B_actual_pad[82])@B_actual_box[82]
guide=pose_interp(guide_box,source_times)
shift=B_actual_box[82]@np.linalg.inv(guide_box[82])
shifted=np.einsum("ij,njk->nik",shift,guide)
blend=smooth((source_times-ACQUIRE)/(BLEND_END-ACQUIRE))
box_path=pose_blend(shifted,guide,blend)
# Follow the already passing physical object route after the short alignment.
# Its post-release box remains supported while the original physical wrist trace provides withdrawal.
held_pad=box_path@np.linalg.inv(lock)
withdraw=pose_interp(guide_withdraw_pad,source_times)
withdraw_blend=smooth((source_times-RELEASE_SOURCE)/(WITHDRAW_END-RELEASE_SOURCE))
pad_path=pose_blend(held_pad,withdraw,withdraw_blend)
# Before F82 the B acquisition targets and object reference are byte-identical.
data["T_world_object"][:82]=original["T_world_object"][:82]
data["T_world_object"][82:]=box_path[82:]
data["T_world_pad"][:82]=original["T_world_pad"][:82]
data["T_world_pad"][82:]=pad_path[82:]
data["T_pad_object"][:82]=original["T_pad_object"][:82]
data["T_pad_object"][82:]=np.linalg.inv(pad_path[82:])@box_path[82:]
# Hold the B closed grip through the support gate; use the validated trace's opening targets for withdrawal.
closed=original["grip"][82].copy()
data["grip"][:82]=original["grip"][:82]
data["grip"][82:]=closed
open_rows=source_times>=RELEASE_SOURCE
data["grip"][open_rows]=sample_array(guide_grip,source_times[open_rows])
# Keep hand/gripper metadata coherent with the new pad/object targets.
pad_to_gripper=np.linalg.inv(original["T_world_pad"][82])@original["T_world_gripper"][82]
data["T_world_gripper"][82:]=pad_path[82:]@pad_to_gripper
data["T_gripper_object"][82:]=np.linalg.inv(data["T_world_gripper"][82:])@box_path[82:]
data["contact_blend"][:82]=original["contact_blend"][:82]
data["contact_blend"][82:]=1.0

meta=json.loads((B/"refined/geometry.json").read_text())
finish=meta["finish_456"]
source_events={k:finish[k] for k in ("base_arrival_frame","seat_frame","release_earliest","frozen_ik_through","frozen_target_through")}
source_tail_frames=list(finish["tail"]["frames"])
finish["frozen_run"]=str(B)
for key,value in source_events.items():
    finish[key]=row_for_source(float(value))
finish["tail"]["frames"]=[row_for_source(float(v)) for v in source_tail_frames]
finish["held_object_in_pad"]=lock.tolist()
meta["slow_carry_3x"]={
    "prefix_source_frames_exact": [0,81],
    "lock_source_frame": 82,
    "source_time_frames_formula": "row<82: source_time=row; row>=82: source_time=82+(row-82)/3",
    "simulation_output_fps": FPS,
    "physics_dt_s": 1/250,
    "expanded_rows": n,
    "post_grasp_source_frames_per_sim_sample": RATE,
    "locked_T_pad_box_measured_at_F82": lock.tolist(),
    "box_route_source": "frozen passing physical benchmark exec_trace.npz actual_object; same calibrated scene, supports, mesh and free dynamic actor",
    "box_route_trace_sha256": guide_trace_sha,
    "B_acquisition_trace_sha256": b_trace_sha,
    "route_alignment_source_frames": [82,90],
    "post_release_wrist_route_source": "frozen passing physical benchmark exec_trace.npz target_pad, blended over F245-F255 after the measured support/open gate",
    "source_event_frames": source_events,
    "source_tail_frames": source_tail_frames,
    "row_event_frames": {k:finish[k] for k in (*source_events.keys(),)},
    "row_tail_frames": finish["tail"]["frames"],
    "note": "The source-time map is stored separately from contiguous replay-row IDs. It slows target progression only; video remains 30 fps and PhysX dt remains 0.004 s."
}
# Preserve original source event definitions explicitly for review.
finish["source_event_frames"] = source_events
finish["source_tail_frames"] = source_tail_frames
(PKG/"geometry.json").write_text(json.dumps(meta,indent=2)+"\n")
np.savez_compressed(PKG/"paired_targets.npz",**data)

# Verify package invariants and record measured geometry/schedule.
if not np.array_equal(data["T_world_pad"][:82],original["T_world_pad"][:82]):
    raise SystemExit("B prefix pad commands changed")
if not np.array_equal(data["grip"][:82],original["grip"][:82]):
    raise SystemExit("B prefix grip commands changed")
if not np.array_equal(data["T_world_object"][:82],original["T_world_object"][:82]):
    raise SystemExit("B prefix box reference changed")
if not np.allclose(data["T_world_pad"]@data["T_pad_object"],data["T_world_object"],atol=1e-9):
    raise SystemExit("Pad/box transform identity failed")
if not np.array_equal(data["src_frames"],rows) or not np.all(np.diff(data["source_time_frames"])>0):
    raise SystemExit("Replay row/time mapping invalid")
if not np.array_equal(data["grip_states"][:82],original["grip_states"][:82]):
    raise SystemExit("B prefix grip states changed")
if not np.all(data["contact_blend"][82:]==1):
    raise SystemExit("Expected held/contact blend after lock")
position_steps=np.linalg.norm(np.diff(data["T_world_pad"][:, :3, 3],axis=0),axis=1)*1000
rot_steps=np.degrees(Rotation.from_matrix(data["T_world_pad"][:-1,:3,:3].transpose(0,2,1)@data["T_world_pad"][1:,:3,:3]).magnitude())
box_steps=np.linalg.norm(np.diff(data["T_world_object"][:,:3,3],axis=0),axis=1)*1000
assertions={
    "candidate_package":str(PKG),
    "pair_sha256":sha(PKG/"paired_targets.npz"),
    "geometry_sha256":sha(PKG/"geometry.json"),
    "rows":n,
    "source_time_first_last":[float(source_times[0]),float(source_times[-1])],
    "source_time_min_max_step":[float(np.diff(source_times).min()),float(np.diff(source_times).max())],
    "sim_output_fps":FPS,
    "physics_dt_s":0.004,
    "expected_physics_substeps":int(np.floor(n*250/FPS)),
    "B_prefix_rows_exact_0_through_81":{
        "T_world_pad":True,"grip":True,"T_world_object":True,"grip_states":True,
        "source_time_frames":source_times[:82].tolist()==list(map(float,range(82)))
    },
    "locked_T_pad_box":lock.tolist(),
    "B_actual_pad_vs_B_target_F82_mm":float(np.linalg.norm(B_actual_pad[82,:3,3]-original["T_world_pad"][82,:3,3])*1000),
    "B_actual_box_vs_old_physical_route_F82_mm":float(np.linalg.norm(B_actual_box[82,:3,3]-guide_box[82,:3,3])*1000),
    "B_actual_box_vs_old_physical_route_F82_deg":float(np.degrees(Rotation.from_matrix(guide_box[82,:3,:3].T@B_actual_box[82,:3,:3]).magnitude())),
    "box_alignment_blend_source_frames":[82,90],
    "release_withdraw_blend_source_frames":[245,255],
    "max_pad_step_mm":float(position_steps.max()),
    "max_pad_rotation_step_deg":float(rot_steps.max()),
    "max_box_step_mm":float(box_steps.max()),
    "transform_identity_max_abs":float(np.max(np.abs(data["T_world_pad"]@data["T_pad_object"]-data["T_world_object"]))),
    "assets_from_B_sha256":{n:sha(PKG/n) for n in ("case_metric.obj","material.mtl","material_0.png")}
}
(RUN/"candidate_3x_rate_parent"/"package_assertions.json").write_text(json.dumps(assertions,indent=2)+"\n")
print(json.dumps(assertions,indent=2))
