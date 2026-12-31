#!/usr/bin/env python3
import os,sys,importlib,types,json,time,hashlib
from pathlib import Path
import numpy as np
import trimesh
import torch
from omegaconf import DictConfig

import argparse
parser=argparse.ArgumentParser(description="Run isolated MobRT A03 on RAS Stage 3 Y-up GLB")
parser.add_argument("glb",type=Path)
parser.add_argument("out",type=Path)
parser.add_argument("relation_map",type=Path)
parser.add_argument("--mobrt",type=Path,required=True)
args=parser.parse_args()
INPUT=args.glb.resolve()
OUT=args.out.resolve()
OUT.mkdir(parents=True,exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"]=""
MOBRT=args.mobrt.resolve()/"src"
sys.path.insert(0,str(MOBRT))

def pkg(name,rel):
 m=types.ModuleType(name);m.__path__=[str(MOBRT/rel)];m.__package__=name;sys.modules[name]=m;return m
for name,rel in [
 ("mobrt","mobrt"),("mobrt.pipelines","mobrt/pipelines"),
 ("mobrt.pipelines.scene_synthesis","mobrt/pipelines/scene_synthesis"),
 ("mobrt.pipelines.scene_synthesis.reconstruct","mobrt/pipelines/scene_synthesis/reconstruct"),
 ("mobrt.pipelines.scene_synthesis.reconstruct.reconstruct_scene","mobrt/pipelines/scene_synthesis/reconstruct/reconstruct_scene"),
 ("mobrt.pipelines.scene_synthesis.reconstruct.acquire_assets","mobrt/pipelines/scene_synthesis/reconstruct/acquire_assets"),
 ("mobrt.pipelines.scene_synthesis.scenario","mobrt/pipelines/scene_synthesis/scenario"),
 ("mobrt.pipelines.scene_synthesis.scenario.common","mobrt/pipelines/scene_synthesis/scenario/common")]:
 pkg(name,rel)
yrdf=types.ModuleType("yourdfpy");yrdf.URDF=type("URDF",(),{});sys.modules["yourdfpy"]=yrdf
lc=types.ModuleType("langchain_core");lc.__path__=[];sys.modules["langchain_core"]=lc
lm=types.ModuleType("langchain_core.language_models");lm.__path__=[];sys.modules["langchain_core.language_models"]=lm
chat=types.ModuleType("langchain_core.language_models.chat_models");chat.BaseChatModel=type("BaseChatModel",(),{});sys.modules[chat.__name__]=chat
scenario=sys.modules["mobrt.pipelines.scene_synthesis.scenario"]
resource_mod=importlib.import_module("mobrt.pipelines.scene_synthesis.scenario.common.resource")
object_mod=importlib.import_module("mobrt.pipelines.scene_synthesis.scenario.common.object")
scenario.AssetResource=resource_mod.AssetResource
scenario.Pose=object_mod.Pose
scenario.SceneObject=object_mod.SceneObject
scenario.RoomLayoutContext=type("RoomLayoutContext",(),{})
canonical=types.ModuleType("mobrt.pipelines.scene_synthesis.reconstruct.reconstruct_scene.canonical_orientation")
canonical.canonicalize_with_vlm=lambda *args,**kwargs:None
sys.modules[canonical.__name__]=canonical
layout_mod=importlib.import_module("mobrt.pipelines.scene_synthesis.reconstruct.reconstruct_scene.layout_reconstructor")
sdf_mod=importlib.import_module("mobrt.pipelines.scene_synthesis.reconstruct.reconstruct_scene.sdf_geometry")
Pose,SceneObject=object_mod.Pose,object_mod.SceneObject
LayoutReconstructor=layout_mod.LayoutReconstructor
SDFGeometry=sdf_mod.SDFGeometry
ensure_watertight_components=sdf_mod.ensure_watertight_components

class MemoryResource:
 def __init__(self,mesh): self.mesh=mesh
 def load_scene(self,base_frame="resource",use_collision_geometry=False,configuration=None):
  s=trimesh.Scene();s.add_geometry(self.mesh.copy(),node_name=base_frame+"_mesh");return s

def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def mat_pose(p):
 import transforms3d as t3d
 T=np.eye(4);T[:3,:3]=t3d.quaternions.quat2mat(p.quaternion);T[:3,3]=p.position;return T
def world_mesh(obj): return obj.as_world_scene(use_collision_geometry=False).to_geometry()
def bounds(m): return {"bounds_min":np.asarray(m.bounds[0]).tolist(),"bounds_max":np.asarray(m.bounds[1]).tolist(),"center":np.asarray(m.bounds.mean(axis=0)).tolist()}
def coverage(c,p):
 cmin,cmax=np.asarray(c[0]),np.asarray(c[1]);pmin,pmax=np.asarray(p[0]),np.asarray(p[1])
 ov=np.maximum(0.,np.minimum(cmax[:2],pmax[:2])-np.maximum(cmin[:2],pmin[:2]))
 area=float(np.prod(np.maximum(0.,cmax[:2]-cmin[:2])))
 return {"xy_overlap_area":float(ov.prod()),"child_xy_coverage_ratio":float(ov.prod()/area) if area>0 else None}
def save_glb(objs,path):
 s=trimesh.Scene()
 A=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]],float)
 lines=[]
 for v in np.arange(-5,5.01,.5):
  lines.append(trimesh.load_path(np.array([[v,-5,0],[v,5,0]])))
  lines.append(trimesh.load_path(np.array([[-5,v,0],[5,v,0]])))
 s.add_geometry(trimesh.util.concatenate(lines),node_name="grid_z0")
 for uid,obj in objs.items():
  m=obj.resource.mesh.copy();m.apply_transform(mat_pose(obj.pose));s.add_geometry(m,node_name=uid)
 s.apply_transform(A);s.export(str(path))
def anchor_error(mesh, points):
 from scipy.spatial import cKDTree
 verts=np.asarray(mesh.vertices)
 tree=cKDTree(verts[::max(1,len(verts)//30000)])
 return np.quantile(tree.query(points)[0],[.5,.9])

def retry_layer(layout,children,fixed,sdfs,edges,relative,initial,anchors,original):
 # Re-seed in the settled parent's frame. Reuse MobRT contact and collision solving.
 from copy import deepcopy
 baseline={u:deepcopy(o.pose) for u,o in children.items()}
 audit={}
 retry=dict(relative)
 for uid,p in edges.items():
  if uid not in anchors:continue
  span=float(np.linalg.norm(initial[uid].extents))
  if span<1e-8:continue
  before=anchor_error(initial[uid],anchors[uid])/span
  after=anchor_error(world_mesh(children[uid]),anchors[uid])/span
  audit[uid]=dict(stage3=before.tolist(),native=after.tolist(),status="native")
  if before[0]<.08 and after[0]>before[0]+max(.01,.1*before[0]):
   retry[uid]=fixed[p].pose.inv()*original[uid]
   audit[uid]["status"]="retry"
 targets=[u for u,row in audit.items() if row["status"]=="retry"]
 if not targets:return audit
 def penetration(uid):
  p=edges[uid]
  verts=np.asarray(world_mesh(children[uid]).vertices)
  pts=verts[::max(1,len(verts)//4096)]
  sd=sdfs[p].signed_distance((pts-fixed[p].pose.position) @ mat_pose(fixed[p].pose)[:3,:3])
  return np.array([np.mean(sd<-.005),max(0.,-float(np.min(sd)))])
 old={u:penetration(u) for u in edges}
 # A rejected sibling must not discard an independent, safe improvement.
 # Evaluate the entire trial before mixing any poses. Never mix poses whose
 # bounds overlap after rollback; retain joint solutions when all checks pass.
 old_bounds={u:np.asarray(world_mesh(children[u]).bounds).copy() for u in edges}
 keep=set()
 try:
  trial=dict(children)
  layout._settle_manipulands(trial,fixed,dict(sdfs),dict(edges),retry,
      optimize_steps=300,anchor_weight=0.2,penetration_weight=100.0)
  if set(trial)!=set(edges):
   raise RuntimeError("retry changed support membership")
  failed=set()
  for u in edges:
   reasons=[]
   new_pen=penetration(u)
   if not np.isfinite(new_pen).all() or np.any(new_pen>old[u]+1e-6):
    reasons.append("parent_penetration")
   if u not in audit:
    if not np.allclose(mat_pose(children[u].pose),mat_pose(baseline[u]),atol=1e-5,rtol=0):
     reasons.append("unanchored_motion")
   else:
    dist=anchor_error(world_mesh(children[u]),anchors[u])/np.linalg.norm(initial[u].extents)
    prev=np.asarray(audit[u]["native"])
    if not np.isfinite(dist).all() or np.any(dist>prev+1e-6):
     reasons.append("anchor_regression")
    if u in targets and dist[0]>=.95*prev[0]:
     reasons.append("insufficient_improvement")
    audit[u].update(candidate=dist.tolist(),retry_reasons=reasons,
                    parent_penetration_before=old[u].tolist(),parent_penetration_trial=new_pen.tolist())
   if reasons:failed.add(u)
  candidates=set(edges)
  if failed:
   candidates=set(targets)-failed
   # Iteratively check against every restored sibling, including new rollbacks.
   while candidates:
    rejected=set()
    for u in sorted(candidates):
     lo,hi=world_mesh(children[u]).bounds
     for v in sorted(set(edges)-candidates):
      vlo,vhi=old_bounds[v]
      if not (np.any(hi<vlo-1e-6) or np.any(vhi<lo-1e-6)):
       audit[u]["retry_reasons"].append("rollback_bounds_overlap:"+v)
       rejected.add(u)
       break
    if not rejected:break
    candidates-=rejected
  keep=candidates
 except RuntimeError as exc:
  for u in targets:audit[u]["retry_error"]=str(exc)
 finally:
  for u,pose in baseline.items():
   if u not in keep:children[u].pose=pose
 for u in targets:audit[u]["status"]="accepted" if u in keep else "reverted"
 return audit

def reseat_contact(uid,parent,objs,sdfs,layout,anchors,siblings):
 # Only replay-confirmed failures. Search local XY on the same support level.
 from scipy.spatial import cKDTree
 pitch=.008
 obj,base=objs[uid],objs[parent]
 R=mat_pose(base.pose)[:3,:3]
 surfaces=layout._extract_support_surfaces(sdfs[parent],base.pose.position,R,xy_step_m=pitch)
 if not surfaces:return {"status":"no_surface"}
 mesh=world_mesh(obj)
 vertices=np.asarray(mesh.vertices)
 bottom=mesh.bounds[0,2]
 patch=vertices[vertices[:,2]<=bottom+min(.01,mesh.extents[2]*.2)]
 center=patch[:,:2].mean(axis=0)
 span=float(np.linalg.norm(mesh.extents))
 radius=min(.15,max(.04,span*.8))
 points=np.concatenate(surfaces)
 dist=np.linalg.norm(points[:,:2]-center,axis=1)
 near=points[(dist<=radius)&(np.abs(points[:,2]-bottom)<=max(.025,.25*span))]
 if not len(near):return {"status":"no_local_surface","radius":radius}
 tree=cKDTree(points)
 samples=vertices[::max(1,len(vertices)//1500)]
 def signed(name,pts):
  pose=objs[name].pose
  return sdfs[name].signed_distance((pts-pose.position)@mat_pose(pose)[:3,:3])
 baseline=anchor_error(mesh,anchors[uid])[0] if uid in anchors else None
 others={k:world_mesh(objs[k]).bounds for k in sdfs if k not in (uid,parent)}
 if baseline is not None and baseline>span:
  return dict(status="parent_or_asset_review",parent=parent,anchor_before=float(baseline),
              object_diagonal=span,reason="anchor_error_larger_than_object")
 # Conservative convex XY envelopes. AABB rejection alone discards safe
 # diagonal placements. A positive separating gap guarantees no XY overlap.
 from scipy.spatial import ConvexHull
 def outline(pts):
  lo=pts.min(axis=0);hi=pts.max(axis=0)
  if np.linalg.matrix_rank(pts-pts[0])<2:
   return np.array([lo,[lo[0],hi[1]],hi,[hi[0],lo[1]]])
  return pts[ConvexHull(pts).vertices]
 hull=outline(vertices[:,:2])
 barriers={}
 for k in siblings:
  if k==uid or k not in others:continue
  other=outline(np.asarray(world_mesh(objs[k]).vertices)[:,:2])
  edges=np.vstack([np.roll(h,-1,axis=0)-h for h in (hull,other)])
  axes=edges[:,::-1]*np.array([-1.,1.])
  axes=axes[np.linalg.norm(axes,axis=1)>1e-9]
  axes/=np.linalg.norm(axes,axis=1)[:,None]
  left=hull@axes.T;right=other@axes.T
  barriers[k]=(axes,right.min(0)-left.max(0)-.002,right.max(0)-left.min(0)+.002)
 def conflicts(k,delta):
  axes,lower,upper=barriers[k]
  shifts=axes@delta[:2]
  return not (np.any(shifts<lower) or np.any(shifts>upper))
 best=None
 reasons={}
 def reject(reason):reasons[reason]=reasons.get(reason,0)+1
 order=np.argsort(np.linalg.norm(near-np.r_[center,bottom],axis=1))
 # Require a patch around the contact centroid, not just a matching height.
 # The bottom band alone can balance on a rim while the centre lies outside.
 # Require a horizontal disk under the centre AND clearance around the base.
 xy=mesh.bounds.mean(axis=0)[:2]-center
 theta=np.arange(16)*np.pi/8
 ring=np.c_[np.cos(theta),np.sin(theta)]
 extent=float(min(mesh.extents[:2]))
 offsets=np.vstack([xy,xy+ring*max(pitch*1.5,.48*extent),xy+ring*.25*extent,
                    (patch[::max(1,len(patch)//64),:2]-center)*.85])
 hit=tree.query(near[:,None,:]+np.c_[offsets,np.zeros(len(offsets))])[0]<pitch*1.15
 coverage=np.mean(hit,axis=1)
 coverage[~hit[:,:33].all(axis=1)]=0.
 ranked=sorted(order,key=lambda i:np.linalg.norm(near[i,:2]-center)+.4*span*(1-coverage[i]))
 # signed_distance constructs a BVH per call, so query candidates in batches.
 ids=[i for i in ranked if coverage[i]>=.95][:256]
 if not ids:return dict(status="insufficient_patch",parent=parent)
 shifts=near[ids]-np.r_[center,bottom]
 def batch(pts,deltas):
  for start in range(0,len(deltas),max(1,200000//len(pts))):
   ds=deltas[start:start+max(1,200000//len(pts))]
   yield from signed(parent,(pts[None,:,:]+ds[:,None,:]).reshape(-1,3)).reshape(len(ds),-1)
 valid=[]
 for i,delta,sd in zip(ids,shifts,batch(samples,shifts)):
  if not np.isfinite(sd).all() or sd.min() < -pitch:reject("penetration");continue
  delta[2]-=np.clip(sd.min(),-pitch,pitch)
  if abs(delta[2])>max(.025,.25*span):reject("height");continue
  valid.append((i,delta))
 # Rank with sparse samples, verify shortlisted candidates on ALL vertices.
 # A single bowl may contain over 1M triangles. Rebuilding BVHs per seed
 # dominated the retry. Never accept a sampled-only contact.
 ranked_valid=[]
 for i,delta in valid:
  # An open visual bowl can nest while its SAPIEN convex body cannot.
  # Avoid resting a child on another child of the same parent.
  lo,hi=mesh.bounds+delta
  if any(k!=uid and k in others and np.all(hi+.002>others[k][0]) and
         np.all(lo-.002<others[k][1]) and conflicts(k,delta) for k in siblings):
   reject("sibling_envelope");continue
  err=None if baseline is None else float(anchor_error(mesh,anchors[uid]-delta)[0])
  if err is not None and err>baseline+.10*span:reject("anchor");continue
  score=np.linalg.norm(delta)+.4*span*(1-coverage[i])+(err or 0)
  ranked_valid.append((float(score),int(i),delta,err))
 for score,i,delta,err in sorted(ranked_valid,key=lambda row:row[0])[:6]:
  full=signed(parent,vertices+delta)
  if not np.isfinite(full).all() or not -.002<=full.min()<=.003:reject("gap_or_penetration");continue
  lo,hi=mesh.bounds+delta
  if any(not (np.any(hi<bb[0]) or np.any(lo>bb[1])) and
         np.min(signed(k,vertices+delta))<-.002 for k,bb in others.items()):
   reject("other_collision");continue
  best=(score,delta.copy(),float(coverage[i]),float(full.min()),err)
  break
 audit=dict(parent=parent,rejected=reasons,radius=radius,anchor_before=baseline)
 if best is None:return dict(audit,status="no_safe_candidate")
 _,delta,cov,gap,err=best
 obj.pose.position+=delta
 return dict(audit,status="candidate",delta=delta.tolist(),patch_coverage=cov,min_sdf=gap,anchor_after=err)

def main():
 if not INPUT.is_file(): raise FileNotFoundError(INPUT)
 np.random.seed(42);torch.manual_seed(42);t0=time.perf_counter()
 src=trimesh.load(str(INPUT),force="scene")
 node_names=sorted(n for n in src.graph.nodes_geometry if n!="grid_z0")
 expected=set(node_names)
 mapping=json.loads(args.relation_map.read_text())
 if not isinstance(mapping,dict) or set(mapping)!=expected:
  raise ValueError("GLB / parent ID mismatch")
 for k,p in mapping.items():
  if not isinstance(p,str) or p not in expected | {"floor","unknown"} or p==k:
   raise ValueError(f"Invalid support {k} -> {p}")
 # Only components rooted at the floor can be settled. Retain all other
 # meshes at their observed poses, including descendants of unknown roots.
 depths={}
 for uid in node_names:
  chain=[]
  cursor=uid
  while cursor not in ("floor","unknown"):
   if cursor in chain:
    raise ValueError(f"Support cycle: {chain + [cursor]}")
   chain.append(cursor)
   cursor=mapping[cursor]
  if cursor=="floor":
   depths[uid]=len(chain)-1
 unresolved=sorted(expected-set(depths))
 rels={k:{"relation":"unresolved" if k in unresolved else "supported by","parent":p}
       for k,p in mapping.items()}
 if not depths:raise ValueError("No floor-rooted support component")
 if not unresolved and max(depths.values())==0:raise ValueError("No object support edges")
 A=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]],float)
 Ainv=np.linalg.inv(A)
 objs={};initial={};input_node_transforms={}
 for uid in node_names:
  trans,gname=src.graph.get(uid)
  m=src.geometry[gname].copy()
  m.apply_transform(trans)
  m.apply_transform(Ainv)
  c=np.asarray(m.bounds.mean(axis=0),float)
  local=m.copy();local.vertices=np.asarray(local.vertices,dtype=np.float64)-c
  objs[uid]=SceneObject(uid=uid,task_role="target" if mapping[uid]!="floor" else "support",
       resource=MemoryResource(local),pose=Pose(c,np.array([1.,0.,0.,0.])),scale=1.0)
  initial[uid]=world_mesh(objs[uid])
  input_node_transforms[uid]=trans.tolist()
 from copy import deepcopy
 original={uid:deepcopy(obj.pose) for uid,obj in objs.items()}
 anchors={}
 checks={}
 if os.getenv("RAS_INSTANCE_REFIT","1")=="1" and (OUT/"instance_anchors.npz").is_file():
  with np.load(OUT/"instance_anchors.npz",allow_pickle=False) as data:
   anchors={k:data[k] for k in data.files if k in objs}
 initial_bounds={u:bounds(m) for u,m in initial.items()}
 layout=LayoutReconstructor(DictConfig({"max_workers":1,"pitch_m":0.008,"seed":42}),vlm=None)
 floor_ids=[i for i in node_names if rels[i]['parent']=='floor']
 parents={k:v["parent"] for k,v in rels.items() if depths.get(k,0)>0}
 # MobRT requires the observed relative poses before moving any support.
 parent_relative={u:objs[p].pose.inv()*objs[u].pose for u,p in parents.items()}
 floor_snap={}
 fit={}
 if os.getenv("RAS_FLOOR_FIT")=="1" and (OUT/"support_integrity.json").is_file():
  fit=json.loads((OUT/"support_integrity.json").read_text()).get("floor_fit",{})
 for uid in floor_ids:
  if fit.get(uid,{}).get("status") in ("candidate","level_review"):
   import transforms3d as t3d
   rot=np.asarray(fit[uid]["rotation"])
   if not np.allclose(rot.T@rot,np.eye(3)) or np.linalg.det(rot)<0:
    raise ValueError("Invalid floor rotation")
   pos=objs[uid].pose.position.copy()
   xy=np.asarray(fit[uid].get("offset_xy",[0.,0.]),dtype=float)
   if xy.shape!=(2,) or not np.isfinite(xy).all():
    raise ValueError("Invalid floor XY correction")
   pos[:2]+=xy
   objs[uid].pose=Pose(pos,t3d.quaternions.mat2quat(rot))
  delta=layout._snap_to_surface(world_mesh(objs[uid]),np.zeros(3),np.array([0.,0.,1.]))
  expected_z=fit.get(uid,{}).get("predicted_snap_z")
  if expected_z is not None and not np.isclose(delta[2],expected_z,atol=1e-5):
   raise ValueError(f"Scored pose and native floor snap disagree for {uid}")
  objs[uid].pose.position+=delta
  floor_snap[uid]=np.asarray(delta).tolist()
 # Do not transfer an erroneous support tilt to objects observed upright.
 for child,parent in parents.items():
  if fit.get(parent,{}).get("method")=="level_top":
   parent_relative[child]=objs[parent].pose.inv()*objs[child].pose
 supporters={u:objs[u] for u in set(parents.values())}













 cached=os.getenv("RAS_CONTACT_BASE_A03")
 if cached:
  import transforms3d as t3d
  prev=Path(cached).resolve(strict=True)
  base=json.loads((prev/"metrics.json").read_text())
  if (base["input_sha256"]!=sha(INPUT) or base["source"]!=[sha(args.relation_map)]
      or base["output_sha256"]!=sha(prev/"final_scene_mobrt_a03.glb")
      or base["relation_graph"]!=rels or base["floor_fit"]!=fit):
   raise ValueError("Contact baseline mismatch: mesh, parents or floor")
  with np.load(prev/"instance_anchors.npz",allow_pickle=False) as orig:
   if set(orig.files)!=set(anchors) or not all(np.array_equal(orig[k],anchors[k]) for k in anchors):
    raise ValueError("Anchor mismatch")
  tf=json.loads((prev/"transforms_before_after.json").read_text())
  for u in objs:
   mat=np.array(tf[u]["output_pose_zup"])
   objs[u].pose=Pose(mat[:3,3].copy(),t3d.quaternions.mat2quat(mat[:3,:3]))
   if not np.allclose(world_mesh(objs[u]).bounds,np.array([base["objects"][u]["output"][k] for k in ("bounds_min","bounds_max")]),atol=1e-5):
    raise ValueError("Cached pose mismatch: "+u)
  print("contact baseline",prev,flush=True)
 print("building collision SDFs",flush=True)
 sdf_start=time.perf_counter();sdfs={};collision={}
 for uid in sorted(set(supporters)|set(parents)):
  visual=objs[uid].resource.mesh
  watertight=ensure_watertight_components(visual.copy())
  collision[uid]={"input_faces":int(len(visual.faces)),"input_watertight":bool(visual.is_watertight),
                  "collision_faces":int(len(watertight.faces)),"collision_watertight":bool(watertight.is_watertight),
                  "changed_topology":bool(len(watertight.faces)!=len(visual.faces) or not visual.is_watertight)}
  sdfs[uid]=SDFGeometry(watertight,pitch_m=0.008)
 sdf_elapsed=time.perf_counter()-sdf_start
 contact_ids=set(filter(None,os.getenv("RAS_CONTACT_REPAIR_IDS","").split(",")))
 if contact_ids-set(parents):raise ValueError("Contact retry needs resolved non-floor parents: "+str(contact_ids-set(parents)))
 contact_audit={}
 if cached and (not contact_ids or contact_ids.intersection(parents.values())):
  raise ValueError("Cached contact retry requires explicit leaf objects")
 print("SDF seconds",sdf_elapsed,flush=True)
 solve_start=time.perf_counter()
 for level in range(1,max(depths.values())+1):
  edges={u:p for u,p in parents.items() if depths[u]==level}
  children={u:objs[u] for u in edges}
  fixed={p:objs[p] for p in sorted(set(edges.values()))}
  # The native helper removes unsupported nodes in place. Never let an
  # incomplete solve silently mutate the authoritative graph or SDF cache.
  if not cached:
   layout._settle_manipulands(children,fixed,dict(sdfs),dict(edges),
       {u:parent_relative[u] for u in edges},optimize_steps=1000,
       anchor_weight=0.2,penetration_weight=100.0)
   dropped=set(edges)-set(children)
   if dropped:
    raise RuntimeError(f"MobRT found no support surface for {sorted(dropped)}")
   if anchors:
    checks.update(retry_layer(layout,children,fixed,sdfs,edges,
        {u:parent_relative[u] for u in edges},initial,anchors,original))
  for uid in sorted(contact_ids.intersection(edges)):
   contact_audit[uid]=reseat_contact(uid,edges[uid],objs,sdfs,layout,anchors,
       [u for u in edges if edges[u]==edges[uid]])
  if contact_ids:(OUT/"contact_retry.json").write_text(json.dumps(contact_audit,indent=2))
 solve_elapsed=time.perf_counter()-solve_start
 out_world={u:world_mesh(o) for u,o in objs.items()}
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
 from tools.refine_inter_object_placement import separate_floor_groups
 if cached:
  seat_audit=base["seat_audit"];clearance=base["floor_clearance"]
 else:
  seat_audit={}
  if os.getenv("RAS_FLOOR_FIT")=="1":
   from tools.ground_fix import seat_floor_leaves
   import transforms3d as t3d
   corrections,seat_audit=seat_floor_leaves(out_world,mapping)
   for name,transform in corrections.items():
    pose=transform@mat_pose(objs[name].pose)
    objs[name].pose=Pose(pose[:3,3].copy(),t3d.quaternions.mat2quat(pose[:3,:3]))
  shifts,clearance=separate_floor_groups(out_world,mapping)
  for name,delta in shifts.items():
   objs[name].pose.position+=delta
 metrics={}
 for uid,m in out_world.items():
  if uid in anchors:
   span=max(float(np.linalg.norm(initial[uid].extents)),1e-9)
   start=anchor_error(initial[uid],anchors[uid])/span
   end=anchor_error(m,anchors[uid])/span
   checks.setdefault(uid,{"status":"audit_only"}).update(
     stage3=start.tolist(),final=end.tolist(),
     review=bool(end[0]>start[0]+max(.01,.1*start[0]) or end[0]>.08))
  else:
   checks[uid]={"status":"no_instance_points"}
  parent=parents.get(uid)
  if parent:
   pb=out_world[parent].bounds
   row={"parent":parent,"input":initial_bounds[uid],"output":bounds(m),
        "displacement":float(np.linalg.norm(np.asarray(bounds(m)["center"])-np.asarray(initial_bounds[uid]["center"]))),
        "support_gap_aabb":float(m.bounds[0,2]-pb[1,2]),**coverage(m.bounds,pb)}
   sample=np.asarray(m.vertices)[::max(1,len(m.vertices)//10000)]
   sdf=sdfs[parent].signed_distance((sample-objs[parent].pose.position) @ mat_pose(objs[parent].pose)[:3,:3])
   row.update({"collision_sdf_sample_count":int(len(sdf)),"collision_sdf_inside_ratio":float(np.mean(sdf < -0.005)),
               "collision_sdf_max_penetration":float(max(0.,-float(np.min(sdf))))})
  else:
   row={"parent":rels[uid]["parent"],"input":initial_bounds[uid],"output":bounds(m),
        "displacement":float(np.linalg.norm(np.asarray(bounds(m)["center"])-np.asarray(initial_bounds[uid]["center"]))),
        "support_gap_aabb":float(m.bounds[0,2]),"xy_overlap_area":None,"child_xy_coverage_ratio":None}
  if uid in unresolved:
   row.update(support_gap_aabb=None,placement_status="unresolved_keep_stage3")
  before=np.asarray(initial_bounds[uid]["center"]);after=np.asarray(bounds(m)["center"])
  row["input_center_to_output_center_delta"]= (after-before).tolist()
  metrics[uid]=row
 transforms={}
 for uid,obj in objs.items():
  transforms[uid]={"input_node_transform_yup":input_node_transforms[uid],"input_pose_zup":mat_pose(Pose(np.asarray(initial_bounds[uid]["center"]),np.array([1.,0,0,0]))).tolist(),
                   "output_pose_zup":mat_pose(obj.pose).tolist(),"output_bounds_zup":np.asarray(out_world[uid].bounds).tolist()}
 path=OUT/"final_scene_mobrt_a03.glb";save_glb(objs,path)
 savej=lambda p,x:Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 savej(OUT/"relations.json",{"status":"instance_level_relation_set_for_native_mobrt_a03","relations":rels})
 savej(OUT/"transforms_before_after.json",transforms)
 mdata={"status":"partial" if unresolved else "success","unresolved":unresolved,"support_depths":depths,"solver":"MobRT LayoutReconstructor._snap_to_surface + _settle_manipulands (existing native helper)","method":"direct A03 layout resolution; not A04/SAPIEN physics",
  "input_glb":str(INPUT),"input_sha256":sha(INPUT),"input_nodes":node_names,"input_node_transforms_world":input_node_transforms,
  "input_yup_to_zup_applied_once":Ainv.tolist(),"output_glb":str(path),"output_sha256":sha(path),
  "output_node_count":len(objs),"relation_graph":rels,"solver_config":{"pitch":0.008,"max_evaluations":1000,"anchor_weight":0.2,"penetration_weight":100.0,"seed":42},
  "contact_baseline":cached,"contact_retry":contact_audit,"seat_audit":seat_audit,"floor_clearance":clearance,"floor_fit":fit,"floor_snap_translation":floor_snap,"collision_geometry_repair":collision,"sdf_build_seconds":sdf_elapsed,
  "solve_seconds":solve_elapsed,"total_elapsed_seconds":time.perf_counter()-t0,
  "instance_fit":checks,"objects":metrics,"transforms_before_after_path":str(OUT/"transforms_before_after.json"),
  "source":[sha(args.relation_map)],
  "relation_map":str(args.relation_map),
  "units":"same numeric RAS/MobRT scene coordinates as the Stage3 basic GLB; no new global transform"}
 savej(OUT/"metrics.json",mdata)
 print(json.dumps({"status":mdata["status"],"objects":len(objs),"sdf_seconds":sdf_elapsed,"solve_seconds":solve_elapsed,"output":str(path),"sha256":sha(path)},ensure_ascii=False),flush=True)
if __name__=="__main__":main()