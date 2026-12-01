import json,hashlib
from pathlib import Path
import numpy as np,trimesh,sys
from scipy.spatial.transform import Rotation,Slerp
root=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch")
src=root/"wood_white_contact_anchored_376f_linearroute.npz"
trace=root/"mobile-plan-linearroute/replay-load-guard/exec_trace.npz"
f=np.load(src);d={k:f[k].copy() for k in f.files};t=np.load(trace);frames=d["src_frames"];index={int(x):i for i,x in enumerate(frames)}
# Stable relation measured during clear, bilateral airborne carry.
rel=np.linalg.inv(t["actual_pad"])@t["actual_object"]; use=(t["source_frames"]>=450)&(t["source_frames"]<=500)
Tmed=np.eye(4);Tmed[:3,:3]=Rotation.from_matrix(rel[use,:3,:3]).mean().as_matrix();Tmed[:3,3]=np.median(rel[use,:3,3],axis=0)
# Blend the original contact pair only once the object has settled into that actual carry relation.
a,b=430,480;iA,iB=index[a],index[b];T0=d["T_pad_object"][iA].copy();R0=Rotation.from_matrix(T0[:3,:3]);R1=Rotation.from_matrix(Tmed[:3,:3]);sl=Slerp([0.,1.],Rotation.concatenate([R0,R1]))
for fr in range(a,b+1):
 i=index[fr];u=(fr-a)/(b-a);u=u*u*(3.-2.*u)
 d["T_pad_object"][i,:3,:3]=sl([u]).as_matrix()[0];d["T_pad_object"][i,:3,3]=T0[:3,3]*(1-u)+Tmed[:3,3]*u
for fr in range(b+1,576):
 i=index[fr];d["T_pad_object"][i]=Tmed
for fr in range(a,576):
 i=index[fr];d["T_world_pad"][i]=d["T_world_object"][i]@np.linalg.inv(d["T_pad_object"][i]);d["T_world_gripper"][i]=d["T_world_pad"][i];d["T_gripper_object"][i]=d["T_pad_object"][i]
# Withdraw after open and keep the corrected request through every remaining source frame.
ir,ie=index[576],index[588];seat=d["T_world_pad"][index[575],:3,3].copy();Rseat=d["T_world_pad"][index[575],:3,:3].copy()
for i in range(ir,len(frames)):
 fr=frames[i]
 u=np.clip((fr-576)/(588-576),0.,1.);u=u*u*u*(10.+u*(-15.+6.*u))
 d["T_world_pad"][i,:3,:3]=Rseat;d["T_world_pad"][i,:3,3]=seat+[0,0,.15*u];d["T_world_gripper"][i]=d["T_world_pad"][i]
 d["T_pad_object"][i]=np.linalg.inv(d["T_world_pad"][i])@d["T_world_object"][i];d["T_gripper_object"][i]=d["T_pad_object"][i]
mesh=trimesh.load("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-gravity-placement/collision/bottle_collision_5mm.obj",force="mesh",process=False)
sys.path.insert(0,"/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile");import replay_paired_scene as rp
gaps=[]
for i,fr in enumerate(frames):
 if 228<=fr<576:
  L=np.linalg.inv(d["T_pad_object"][i]);gap=rp.lrt.GRIP_INNER_A+rp.lrt.GRIP_INNER_K*d["grip"][i,0];c=L[:3,3];off=.5*gap*L[:3,1]
  p=np.stack([c-off,c+off]);gaps.extend(float(trimesh.proximity.closest_point_naive(mesh,p[j:j+1])[1][0]*1000) for j in range(2))
maxgap=max(gaps)
assert np.allclose(d["T_world_pad"]@d["T_pad_object"],d["T_world_object"],atol=1e-6)
out=root/"wood_white_contact_anchored_376f_paircorr3.npz";np.savez_compressed(out,**d)
report={"target_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),"calibration_trace_sha256":hashlib.sha256(trace.read_bytes()).hexdigest(),"stable_pair_window":[450,500],"pair_blend_frames":[a,b],"pair_held_through_frame":575,"pair_translation_m":Tmed[:3,3].tolist(),"pair_rotation":Tmed[:3,:3].tolist(),"max_closed_jaw_distance_to_exact_5mm_mesh_mm":maxgap,"full_target_transforms_compose":True,"route_base_reference_unchanged":True,"release_withdraw_frames":[576,588],"withdrawal_holds_to_source_last":True,"physics_run":False}
out.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report,indent=2))


