#!/usr/bin/env python3
import argparse, copy, json, hashlib
from pathlib import Path
import numpy as np, trimesh
from source_support_geometry import build_source_geometry

GLB_TO_ROOM=np.array([[1.,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]])
ROOM_TO_GLB=np.linalg.inv(GLB_TO_ROOM)

def wm(x):
 m=x["original_mesh"].copy();m.apply_transform(x["T"]);return m
def clone(xs):
 return {c:[{"original_mesh":x["original_mesh"].copy(),"T":x["T"].copy()} for x in vs] for c,vs in xs.items()}
def load(glb):
 s=trimesh.load(glb,force="scene",process=False);o={}
 for n in s.graph.nodes_geometry:
  if n=="grid_z0":continue
  try:c,i=n.rsplit("_",1);i=int(i)
  except:continue
  t,g=s.graph[n];m=s.geometry[g].copy();m.apply_transform(t);m.apply_transform(GLB_TO_ROOM)
  o.setdefault(c,[]).append((i,{"original_mesh":m,"T":np.eye(4)}))
 return {c:[x for _,x in sorted(v)] for c,v in o.items()}
def save(xs,p):
 s=trimesh.Scene();lines=[]
 for v in np.arange(-5,5.5,.5):
  lines += [trimesh.load_path(np.array([[v,-5,0],[v,5,0]])),trimesh.load_path(np.array([[-5,v,0],[5,v,0]]))]
 if "floor" not in xs:
  s.add_geometry(trimesh.util.concatenate(lines),node_name="grid_z0")
 for c,vs in xs.items():
  for i,x in enumerate(vs):s.add_geometry(wm(x),node_name=f"{c}_{i}")
 s.apply_transform(ROOM_TO_GLB);s.export(str(p))
def place(xs,p):
 sup=p["support"]; x=xs["plastic bottle"][0];m=wm(x)
 n=np.asarray(p["plane_normal_room"],float);n/=np.linalg.norm(n)
 if n[2]<0:n=-n
 target=np.asarray(p.get("bottle_points_near_plane_room_m",p.get("bottle_points_near_plane_center_room_m")))
 proj=m.vertices@n;low=m.vertices[proj<=proj.min()+.005];delta=target-low.mean(0);x["T"][:3,3]+=delta
 a=wm(x);v=a.vertices;d=(v-np.asarray(p["plane_center_room_m"]))@n;dn=v@n
 q10=np.quantile(dn,.1);contact=d[dn<=q10];base=v[dn<=dn.min()+.005];bb,bt=base.min(0),base.max(0)
 sm=wm(xs[sup][0]);sb=sm.bounds
 ox=max(0,min(bt[0],sb[1,0])-max(bb[0],sb[0,0]));oy=max(0,min(bt[1],sb[1,1])-max(bb[1],sb[0,1]))
 area=max(1e-9,(bt[0]-bb[0])*(bt[1]-bb[1]))
 tri=sm.vertices[sm.faces];fn=sm.face_normals;cc=tri.mean(1);dv=cc-target
 tang=np.linalg.norm(dv-(dv@n)[:,None]*n,axis=1)
 good=(fn@n>.55)&(tang<.30)&(np.abs(dv@n)<.12);zsurf=None;ngood=int(good.sum())
 if ngood and abs(n[2])>.35:
  ii=np.flatnonzero(good);j=ii[np.argmin(tang[ii])];q=cc[j];u=fn[j]
  zsurf=float(q[2]-(u[0]*(target[0]-q[0])+u[1]*(target[1]-q[1]))/u[2])
 return {"frame":int(p["frame"]),"relation":f"plastic bottle_0 supported by {sup}_0",
  "target_contact_room_m":target.tolist(),"applied_translation_room_m":delta.tolist(),
  "translation_length_mm":float(np.linalg.norm(delta)*1000),
  "bottom_patch_plane_gap_mm_median":float(np.median(contact)*1000),
  "bottom_patch_plane_abs_gap_mm_p95":float(np.quantile(np.abs(contact),.95)*1000),
  "projected_AABB_footprint_overlap_ratio":float(ox*oy/area),
  "local_support_top_z_at_contact_m":zsurf,"local_top_triangle_candidates":ngood,
  "bottle_bottom_to_local_top_mm":None if zsurf is None else float((np.median(base[:,2])-zsurf)*1000),
  "bottle_bottom_bounds_room_m":[bb.tolist(),bt.tolist()],"support_mesh_bounds_room_m":sb.tolist()}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--baseline",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
 base,out=a.baseline,a.out;out.mkdir(parents=True,exist_ok=True);glb=base/"ras/final_scene.glb";xs=load(glb)
 from src.sp_refinement import ground_floating_objects,reseat_on_top_objects
 source_relations=json.loads((base/"ras/final_relations.json").read_text())
 rel={f"{c}_{i}":source_relations[c] for c,vs in xs.items() if source_relations.get(c)=="supported by floor" for i in range(len(vs))}
 if set(rel)!={"table_0","wooden chair_0","white plastic chair_0"}:
  raise ValueError("Source relations must ground all three static support instances")
 ground=clone(xs);z0={f"{c}_{i}":float(wm(x).bounds[0,2]) for c,vs in ground.items() if c in ("table","wooden chair","white plastic chair") for i,x in enumerate(vs)}
 ground,n_ground=ground_floating_objects(ground,rel,verbose=True)
 support_xy=np.vstack([wm(x).bounds[:, :2] for c,vs in ground.items() for i,x in enumerate(vs) if f"{c}_{i}" in rel])
 initial_patch,floor,floor_evidence=build_source_geometry(base,support_xy)
 ground["floor"]=[{"original_mesh":floor,"T":np.eye(4)}]
 (out/"source_F000_contact.json").write_text(json.dumps(initial_patch,indent=2)+"\n")
 patches={0:initial_patch}
 for f in (12,588,591):
  data=json.loads(Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/t3-anchor-audit-luna-high/contact_patches.json").read_text())
  patches.update({int(p["frame"]):p for p in data["patches"] if int(p["frame"])==f})
 wood=json.loads(Path(__file__).resolve().with_name("source_wood_contact_patches.json").read_text())
 patches.update({int(p["frame"]):p for p in wood["patches"] if int(p["frame"]) in (180,184,198)})
 states=[(0,"table"),(12,"table"),(198,"wooden chair"),(588,"white plastic chair")];metrics=[]
 for f,sup in states:
  p=dict(patches[f]);p["support"]=sup
  st=clone(ground);r=place(st,p);r["observed_plane_fit_median_residual_mm"]=p.get("plane_fit_median_residual_mm");r["nearest_source_bottle_plane_mm"]=p.get("bottle_nearest_plane_distance_mm");r["w2c_depth_consistency_max_error_m"]=p.get("w2c_depth_consistency_max_error_m");metrics.append(r)
  save(st,out/f"final_scene_stage5_contact_F{f:03d}.glb")
  if f==588:
   ctrl=clone(st);before=float(wm(ctrl["plastic bottle"][0]).bounds[0,2]);ctrl,n=reseat_on_top_objects(ctrl,{"plastic bottle_0":"supported by white plastic chair_0"},placement_strategies={"plastic bottle_0":"on_top"},verbose=True);after=float(wm(ctrl["plastic bottle"][0]).bounds[0,2]);save(ctrl,out/"final_scene_stage5_native_reseat_control_F588.glb");metrics[-1]["native_reseat_control"]={"moves":n,"bottle_bottom_before_m":before,"after_m":after,"upward_delta_mm":(after-before)*1000}
 manifest={"input_glb":str(glb),"input_sha256":hashlib.sha256(glb.read_bytes()).hexdigest(),"stage5_conventions":"GLB y-up undone once to z-up; no coordinate_alignment R,t reapplied; re-export converted once.",
 "native_stage5":"ground_floating_objects applied to static furniture; reseat_on_top_objects retained as F588 baseline control.",
 "adaptation":"Stage5.1/5.2 global bottle relation and Stage5.25 AABB max-Z bottle reseat replaced with exact-frame local point-map contact plane anchoring; separate snapshots.",
 "initial_source_frame":0,"floor":floor_evidence,"source_relations":source_relations,
 "static_supports":{name:"floor_0" for name in rel},
 "observed_states":[{"frame":f,"support":sup} for f,sup in states],
 "unknown_intervals":"No blanket held-by-hand label; transit relation only where visually established.",
 "static_furniture_floor_min_z_before_m":z0,"native_grounded_count":n_ground,"metrics":metrics,
 "limits":["Depth/points are reconstruction estimates, not sensor truth; metric scale and gravity remain unverified.","Snapshots are not a continuous trajectory."]}
 (out/"stage5_contact_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n");print(json.dumps(manifest,indent=2),flush=True)
if __name__=="__main__":main()

