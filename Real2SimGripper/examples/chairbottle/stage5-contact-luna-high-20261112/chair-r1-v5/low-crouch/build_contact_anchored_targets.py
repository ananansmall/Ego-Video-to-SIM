import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
import trimesh
def sm(u):
 u=np.clip(np.asarray(u,float),0,1);return u**3*(10+u*(-15+6*u))
def H(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument("spec",type=Path);a.add_argument("out",type=Path);x=a.parse_args();s=json.loads(x.spec.read_text())
 f0,f1=s["source_range"];frames=np.arange(f0,f1+1);n=len(frames)
 allc=json.loads(Path(s["contact_candidates_json"]).read_text())["candidates"];d={c["candidate_id"]:c for c in allc};w=d[s["wood_candidate_id"]];v=d[s["white_candidate_id"]]
 W=np.array(s["wood_object_center_m"]);V=np.array(s["white_object_center_m"])
 def objT(pos): 
  T=np.repeat(np.eye(4)[None],n,axis=0);T[:,:3,3]=pos;return T
 # smooth world base reference across the verified south/west corridor.
 route=np.zeros((n,3))
 for (fa,pa),(fb,pb) in zip(s["base_route"][:-1],s["base_route"][1:]):
  m=(frames>=fa)&(frames<=fb);u=(frames[m]-fa)/(fb-fa);route[m]=np.array(pa)[None]+u[:,None]*(np.array(pb)-pa)[None]
 route[frames<s["base_route"][0][0]]=s["base_route"][0][1];route[frames>s["base_route"][-1][0]]=s["base_route"][-1][1]
 Rw=np.array(w["root_transform"])[:3,:3];Rv=np.array(v["root_transform"])[:3,:3]
 dw=Rw[:2,:2].T@(W[:2]-np.array(w["base_se2_world"][:2]));dv=Rv[:2,:2].T@(V[:2]-np.array(v["base_se2_world"][:2]))
 trans=sm((frames-s["transfer_window"][0])/(s["transfer_window"][1]-s["transfer_window"][0]))
 local=dw[None]+trans[:,None]*(dv-dw)[None]
 xy=route[:,:2]+(Rw[:2,:2]@local.T).T
 z=np.zeros(n)
 for (fa,za),(fb,zb) in zip(s["z_waypoints"][:-1],s["z_waypoints"][1:]):
  m=(frames>=fa)&(frames<=fb);u=sm((frames[m]-fa)/(fb-fa));z[m]=za+u*(zb-za)
 z[frames<s["z_waypoints"][0][0]]=s["z_waypoints"][0][1];z[frames>s["z_waypoints"][-1][0]]=s["z_waypoints"][-1][1]
 Obj=objT(np.c_[xy,z])
 P=np.eye(4);P[:3,:3]=w["actual_pad_rotation_matrix"];P[:3,3]=w["actual_pad_position_m"]
 Obj0=np.eye(4);Obj0[:3,3]=W
 Tpo=np.linalg.inv(P)@Obj0;Top=np.linalg.inv(Tpo);Pad=Obj@Top
 ix={int(f):i for i,f in enumerate(frames)};approach=s["approach_frame"];p=Pad[ix[approach],:3,3].copy()
 for i,f in enumerate(frames):
  if f<=approach:Pad[i,:3,3]=p+[0,0,s["approach_height_m"]*(1-sm((f-f0)/(approach-f0)))]
 rel=int(s["open_frame"]);clear=int(s["clear_frame"]);seat=Pad[ix[rel],:3,3].copy()
 for i,f in enumerate(frames):
  if rel<=f<=clear:Pad[i,:3,3]=seat+[0,0,s["withdraw_m"]*sm((f-rel)/(clear-rel))]
 Pair=np.linalg.inv(Pad)@Obj;grip=np.full((n,2),s["open_q"]);c0,c1=s["close_frames"]
 for i,f in enumerate(frames):
  if c0<=f<=c1:grip[i]=s["open_q"]+(s["closed_q"]-s["open_q"])*sm((f-c0)/(c1-c0))
  elif c1<f<rel:grip[i]=s["closed_q"]
 states=np.ones(n,np.int32);states[(frames>=c0)&(frames<=c1)]=2;states[(frames>c1)&(frames<rel)]=3;states[frames>=rel]=5
 mesh=trimesh.load(s["collision_obj"],force="mesh",process=False)
 sys.path.insert(0,"/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile");import replay_paired_scene as rp
 localpad=np.linalg.inv(Tpo);gap=rp.lrt.GRIP_INNER_A+rp.lrt.GRIP_INNER_K*s["closed_q"];center=localpad[:3,3];off=.5*gap*localpad[:3,1];query=np.stack([center-off,center+off])
 dist=np.concatenate([trimesh.proximity.closest_point_naive(mesh,query[i:i+1])[1] for i in range(2)]);measured=float(dist.max()*1000)
 qmap=dict(zip(w["joint_names"],w["qpos"]));q0=np.array([qmap[f"right_arm_joint{i}"] for i in range(1,7)]+[qmap[f"torso_joint{i}"] for i in range(1,5)])
 qmap=dict(zip(v["joint_names"],v["qpos"]));q1=np.array([qmap[f"right_arm_joint{i}"] for i in range(1,7)]+[qmap[f"torso_joint{i}"] for i in range(1,5)])
 qseed=q0[None]+trans[:,None]*(q1-q0)[None]
 if not np.allclose(Pad@Pair,Obj,atol=1e-6):raise ValueError("transform reconstruction failed")
 out=x.out.resolve();out.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(out,src_frames=frames,video_fps=s["fps"],grip=grip,grip_states=states,T_world_pad=Pad,T_pad_object=Pair,T_world_object=Obj,T_world_gripper=Pad,T_gripper_object=Pair,base_reference_se2=route,ik_initial_arm_seed_rad=qseed)
 report={"target_npz":str(out),"sha256":H(out),"source_range":[f0,f1],"fps":s["fps"],"frames":n,"wood_candidate":w["candidate_id"],"white_candidate":v["candidate_id"],"base_route":s["base_route"],"transfer_window":s["transfer_window"],"carry_height_m":float(max(z)),"seat_frame_source":s["seat_frame"],"source_open_request_frame":rel,"hand_clear_frame":clear,"jaw_inner_gap_m":float(gap),"measured_jaw_to_exact_collider_max_mm":measured,"jaw_measure_method":"trimesh closest_point_naive on exact 5mm collider using replay_paired_scene calibrated inner jaw model","source_registration":"contact-anchored diagnostic; source camera registration not verified","transform_reconstruction_ok":True,"target_jaw_gap_gate_le_10mm":bool(measured<=10),"physics_run":False}
 out.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report,indent=2))
if __name__=="__main__":main()



