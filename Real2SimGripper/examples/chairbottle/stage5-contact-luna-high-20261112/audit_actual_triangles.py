#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np, trimesh
G=np.array([[1.,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]])
def mesh(s,n):
 T,g=s.graph[n];m=s.geometry[g].copy();m.apply_transform(T);m.apply_transform(G);return m
def audit(scene_path,frame,support,patch):
 s=trimesh.load(scene_path,force="scene",process=False)
 b=mesh(s,"plastic bottle_0");sup=mesh(s,support+"_0")
 n=np.asarray(patch["plane_normal_room"],float);n/=np.linalg.norm(n)
 if n[2]<0:n=-n
 v=b.vertices;proj=v@n;bottom=v[proj<=proj.min()+.005]
 if len(bottom)>160:bottom=bottom[np.linspace(0,len(bottom)-1,160).astype(int)]
 tri=sup.vertices[sup.faces];norm=sup.face_normals
 keep=norm@n>.55;tri=tri[keep];norm=norm[keep]
 d=[];hits=0
 for p in bottom:
  den=norm@(-n)
  good=np.abs(den)>1e-8
  ts=np.full(len(tri),np.nan);ts[good]=np.einsum("ij,ij->i",norm[good],tri[good,0]-p)/den[good]
  valid=good&(ts>=-.01)&(ts<=.40)
  if not np.any(valid):continue
  pts=p-ts[valid,None]*n; tt=tri[valid]; q=pts-tt[:,0];u=tt[:,1]-tt[:,0];w=tt[:,2]-tt[:,0]
  d00=np.einsum("ij,ij->i",u,u);d01=np.einsum("ij,ij->i",u,w);d11=np.einsum("ij,ij->i",w,w)
  d20=np.einsum("ij,ij->i",q,u);d21=np.einsum("ij,ij->i",q,w)
  den2=d00*d11-d01*d01; ok=den2>1e-12
  beta=np.full(len(tt),np.inf);gamma=np.full(len(tt),np.inf)
  beta[ok]=(d11[ok]*d20[ok]-d01[ok]*d21[ok])/den2[ok]
  gamma[ok]=(d00[ok]*d21[ok]-d01[ok]*d20[ok])/den2[ok]
  inside=ok&(beta>=-1e-6)&(gamma>=-1e-6)&(beta+gamma<=1+1e-6)
  if np.any(inside):
   ix=np.flatnonzero(inside)[np.argmin(np.abs(ts[valid][inside]))]
   t=float(ts[valid][ix]);d.append(t);hits+=1
 return {"frame":frame,"support":support,"sampled_bottle_bottom_vertices":len(bottom),"actual_support_triangle_hits":hits,"hit_ratio":hits/max(1,len(bottom)),"clearance_along_patch_normal_mm_median":None if not d else float(np.median(d)*1000),"clearance_along_patch_normal_mm_p95":None if not d else float(np.quantile(d,.95)*1000),"status":"mesh footprint contact" if hits/len(bottom)>.5 and abs(float(np.median(d)) if d else 1) <=.015 else "source-contact proxy; mesh contact not verified"}
root=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle")
old=json.loads((root/"t3-anchor-audit-luna-high/contact_patches.json").read_text());p={int(x["frame"]):x for x in old["patches"]}
wood=json.loads(Path(__file__).resolve().with_name("source_wood_contact_patches.json").read_text());p.update({int(x["frame"]):x for x in wood["patches"]})
out=root/"stage5-contact-luna-high-20261112"; results=[]
for f,sup in [(12,"table"),(198,"wooden chair"),(588,"white plastic chair")]:
 results.append(audit(out/f"final_scene_stage5_contact_F{f:03d}.glb",f,sup,p[f]))
manifest=json.loads((out/"stage5_contact_manifest.json").read_text());manifest["actual_triangle_contact_audit"]=results
(out/"stage5_contact_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
(out/"actual_triangle_contact_audit.json").write_text(json.dumps(results,indent=2)+"\n")
print(json.dumps(results,indent=2))

