#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np,trimesh
root=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle")
dest=root/"stage5-contact-luna-high-20261112"/"corrected-candidates"
def load(path):
 s=trimesh.load(path,force="scene",process=False);o={}
 G=np.array([[1.,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]])
 for name in s.graph.nodes_geometry:
  if name=="grid_z0":continue
  T,g=s.graph[name];m=s.geometry[g].copy();m.apply_transform(T);m.apply_transform(G);o[name]=m
 return o
def intersect(b,s,n,shift=(0,0),scale=1,floor=0):
 proj=b.vertices@n;v=b.vertices[proj<=proj.min()+.005]
 if len(v)>48:v=v[np.linspace(0,len(v)-1,48).astype(int)]
 tri=s.vertices[s.faces].copy();tri[:,:,0]+=shift[0];tri[:,:,1]+=shift[1];tri[:,:,2]=floor+scale*(tri[:,:,2]-floor)
 fn=s.face_normals;norm=fn@n>.50;tri=tri[norm];fn=fn[norm]
 gaps=[];zs=[]
 for p in v:
  den=fn@(-n);ok=np.abs(den)>1e-8;t=np.full(len(tri),np.nan);t[ok]=np.einsum("ij,ij->i",fn[ok],tri[ok,0]-p)/den[ok]
  valid=ok&(t>=-.2)&(t<=.4)
  if not valid.any():continue
  tt=tri[valid];t1=t[valid];pt=p-t1[:,None]*n;d=pt-tt[:,0];u=tt[:,1]-tt[:,0];w=tt[:,2]-tt[:,0]
  a=np.einsum("ij,ij->i",u,u);c=np.einsum("ij,ij->i",w,w);b01=np.einsum("ij,ij->i",u,w);d0=np.einsum("ij,ij->i",d,u);d1=np.einsum("ij,ij->i",d,w);den2=a*c-b01*b01
  ok2=den2>1e-12;beta=np.full(len(tt),np.inf);gamma=beta.copy()
  beta[ok2]=(c[ok2]*d0[ok2]-b01[ok2]*d1[ok2])/den2[ok2];gamma[ok2]=(a[ok2]*d1[ok2]-b01[ok2]*d0[ok2])/den2[ok2]
  inside=ok2&(beta>=-1e-6)&(gamma>=-1e-6)&(beta+gamma<=1+1e-6)
  if inside.any():
   j=np.flatnonzero(inside)[np.argmin(np.abs(t1[inside]))];gaps.append(float(t1[j]));zs.append(float(pt[inside][np.argmin(np.abs(t1[inside])),2]))
 return len(gaps),len(v),gaps,zs
def main():
 wooddata=json.loads(Path(__file__).resolve().with_name("source_wood_contact_patches.json").read_text());p={x["frame"]:x for x in wooddata["patches"]}[198]
 s=load(root/"stage5-contact-luna-high-20261112/final_scene_stage5_contact_F198.glb");b=s["plastic bottle_0"];seat=s["wooden chair_0"]
 n=np.asarray(p["plane_normal_room"],float);n/=np.linalg.norm(n)
 if n[2]<0:n=-n
 target=np.asarray(p["bottle_points_near_plane_center_room_m"])
 # Search a bounded +/- 8cm XY translation; select highest triangle hit fraction, then minimum displacement.
 best=None
 for dx in np.arange(-.08,.081,.005):
  for dy in np.arange(-.08,.081,.005):
   h,total,g,z=intersect(b,seat,n,(dx,dy))
   score=(h/total,-np.hypot(dx,dy))
   if best is None or score>best[0]:best=(score,dx,dy,h,total,g,z)
 _,dx,dy,h,total,g,z=best
 # With best XY, derive z scale from actual triangle surface hit height relative to floor and same-frame fitted plane.
 fz=float(seat.bounds[0,2]);tcenter=np.asarray(p["plane_center_room_m"])
 plane_z=float(tcenter[2]-(n[0]*(target[0]-tcenter[0])+n[1]*(target[1]-tcenter[1]))/n[2])
 surfz=float(np.median(z)) if z else None
 scale=(plane_z-fz)/(surfz-fz) if surfz is not None and abs(surfz-fz)>1e-6 else 1.
 post=intersect(b,seat,n,(dx,dy),scale,fz)
 result={"translation_xy_m":[float(dx),float(dy)],"source_plane_z_m":plane_z,"seat_surface_z_pre_m":surfz,"floor_anchor_z_m":fz,"z_scale_about_floor":float(scale),"hit_count_before_scale":h,"sample_count":total,"support_ray_gap_median_after_mm":None if not post[2] else float(np.median(post[2])*1000),"support_ray_gap_abs_p95_after_mm":None if not post[2] else float(np.quantile(np.abs(post[2]),.95)*1000),"hit_ratio_after":post[0]/post[1],"candidate_status":"candidate mesh support" if post[0]/post[1]>=.8 and post[2] and abs(float(np.median(post[2])))<=.015 else "source-contact proxy; actual mesh contact remains unresolved"}
 (dest/"wood-search.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
if __name__=="__main__":main()

