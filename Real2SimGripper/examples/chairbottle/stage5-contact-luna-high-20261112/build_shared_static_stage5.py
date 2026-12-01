#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np,trimesh
root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Build shared static Stage 5 snapshots")
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
src, out = args.input, args.out
out.mkdir(parents=True, exist_ok=False)
G=np.array([[1.,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]])
def load(p):
 s=trimesh.load(p,force="scene",process=False);o={}
 for name in s.graph.nodes_geometry:
  if name=="grid_z0":continue
  T,g=s.graph[name];m=s.geometry[g].copy();m.apply_transform(T);m.apply_transform(G);o[name]=m
 return o
def save(o,p):
 s=trimesh.Scene()
 for n,m in o.items():s.add_geometry(m,node_name=n)
 lines=[]
 for v in np.arange(-5,5.5,.5):lines += [trimesh.load_path(np.array([[v,-5,0],[v,5,0]])),trimesh.load_path(np.array([[-5,v,0],[5,v,0]]))]
 if "floor_0" not in o:
  s.add_geometry(trimesh.util.concatenate(lines),node_name="grid_z0")
 s.apply_transform(np.linalg.inv(G));s.export(str(p))
def top_intersections(tri,fn,p,n):
 keep=fn@n>.5;tri=tri[keep];fn=fn[keep]
 den=fn@(-n);ok=np.abs(den)>1e-8;t=np.full(len(tri),np.nan);t[ok]=np.einsum("ij,ij->i",fn[ok],tri[ok,0]-p)/den[ok]
 cand=np.flatnonzero(ok&(t>=-.25)&(t<=.4))
 if not len(cand):return []
 tt=tri[cand];q=p-t[cand,None]*n;d=q-tt[:,0];u=tt[:,1]-tt[:,0];w=tt[:,2]-tt[:,0]
 a=np.einsum("ij,ij->i",u,u);c=np.einsum("ij,ij->i",w,w);b=np.einsum("ij,ij->i",u,w);d0=np.einsum("ij,ij->i",d,u);d1=np.einsum("ij,ij->i",d,w);den2=a*c-b*b
 good=den2>1e-12;be=np.full(len(tt),np.inf);ga=be.copy();be[good]=(c[good]*d0[good]-b[good]*d1[good])/den2[good];ga[good]=(a[good]*d1[good]-b[good]*d0[good])/den2[good]
 inside=good&(be>=-1e-6)&(ga>=-1e-6)&(be+ga<=1+1e-6)
 return [float(t[cand[i]]) for i in np.flatnonzero(inside)]
def gaps(b,s,n):
 proj=b.vertices@n;v=b.vertices[proj<=proj.min()+.005]
 if len(v)>160:v=v[np.linspace(0,len(v)-1,160).astype(int)]
 tri=s.vertices[s.faces];fn=s.face_normals;g=[]
 for q in v:
  hits=top_intersections(tri,fn,q,n)
  if hits:g.append(min(hits,key=abs))
 return {"sampled":len(v),"hits":len(g),"gaps":g}
def align_table_to_initial_contact(table, patch):
    """Level the tabletop as a rigid mesh, then fit its height above z=0."""
    anchor = np.asarray(patch["bottle_points_near_plane_center_room_m"])
    source_normal = np.asarray(patch["plane_normal_room"])
    source_center = np.asarray(patch["plane_center_room_m"])
    up = np.array([0., 0., 1.])
    ray_z = float(table.bounds[1, 2]) + .02
    samples = []
    for dx in (-.035, -.0175, 0., .0175, .035):
        for dy in (-.035, -.0175, 0., .0175, .035):
            point = np.r_[anchor[:2] + [dx, dy], ray_z]
            hits = top_intersections(table.triangles, table.face_normals, point, up)
            if hits:
                samples.append([dx, dy, ray_z - min(hits)])
    if len(samples) < 9:
        raise ValueError("F0 tabletop plane has too few local mesh intersections")
    samples = np.asarray(samples)
    design = np.column_stack((samples[:, :2], np.ones(len(samples))))
    fit, _, rank, _ = np.linalg.lstsq(design, samples[:, 2], rcond=None)
    if rank != 3:
        raise ValueError("F0 tabletop intersections do not constrain a plane")

    mesh_normal = np.r_[-fit[:2], 1.]
    mesh_normal /= np.linalg.norm(mesh_normal)
    rotation, angle = trimesh.geometry.align_vectors(mesh_normal, up, return_angle=True)
    pivot = np.r_[anchor[:2], fit[2]]
    rotation[:3, 3] = pivot - rotation[:3, :3] @ pivot
    table.apply_transform(rotation)
    feet_z = float(table.bounds[0, 2])
    tabletop_z = source_center[2] - (anchor[:2] - source_center[:2]) @ source_normal[:2] / source_normal[2]
    height_scale = tabletop_z / (pivot[2] - feet_z)
    if not np.isfinite(height_scale) or height_scale <= 0:
        raise ValueError("F0 tabletop and ground do not admit a positive height correction")
    table.vertices[:, 2] = (table.vertices[:, 2] - feet_z) * height_scale
    return {
        "source_frame": 0,
        "floor_z_m": 0.0,
        "tabletop_z_m": float(tabletop_z),
        "original_tabletop_tilt_deg": float(np.degrees(angle)),
        "height_scale_about_ground": float(height_scale),
        "local_mesh_ray_count": len(samples),
    }

def chair_seat_plane(chair, anchor):
    up = np.array([0., 0., 1.])
    offsets = np.linspace(-.04, .04, 9)
    samples = []
    for x in offsets:
        for y in offsets:
            point = anchor + [x, y, 0.]
            hits = top_intersections(chair.triangles, chair.face_normals, point, up)
            if hits and abs(min(hits, key=abs)) < .06:
                samples.append([x, y, point[2] - min(hits, key=abs)])
    if len(samples) < 20:
        raise ValueError("Chair contact patch has too few seat intersections")
    samples = np.asarray(samples)
    design = np.c_[samples[:, :2], np.ones(len(samples))]
    plane = np.linalg.lstsq(design, samples[:, 2], rcond=None)[0]
    keep = np.abs(design @ plane - samples[:, 2]) < .008
    plane, _, rank, _ = np.linalg.lstsq(design[keep], samples[keep, 2], rcond=None)
    if rank != 3 or np.count_nonzero(keep) < 20:
        raise ValueError("Chair contact patch does not constrain a seat plane")
    normal = np.r_[-plane[:2], 1.]
    return np.r_[anchor[:2], plane[2]], normal / np.linalg.norm(normal), int(keep.sum())

def align_chair_to_floor(chair, patch):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    anchor = np.asarray(patch["bottle_points_near_plane_center_room_m"])
    pivot, normal, _ = chair_seat_plane(chair, anchor)
    up = np.array([0., 0., 1.])
    rotation, angle = trimesh.geometry.align_vectors(normal, up, return_angle=True)
    rotation[:3, 3] = pivot - rotation[:3, :3] @ pivot
    chair.apply_transform(rotation)
    lowest = float(chair.bounds[0, 2])
    chair.apply_translation([0., 0., -lowest])
    seat_z = float(pivot[2] - lowest)
    # Weld UV seams for connectivity only. The textured mesh keeps its own vertices.
    points, vertex_to_point = np.unique(np.round(chair.vertices, 6), axis=0, return_inverse=True)
    edges = vertex_to_point[chair.edges_unique]
    cutoff = .20 * seat_z
    low = points[:, 2] < cutoff
    edges = edges[low[edges].all(axis=1)]
    adjacency = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(points), len(points))).tocsr()
    _, component = connected_components(adjacency, directed=False)
    labels, counts = np.unique(component[low], return_counts=True)
    feet = labels[counts >= 10]
    if len(feet) != 4:
        raise ValueError(f"Expected four disconnected chair feet below {cutoff:.3f} m, found {len(feet)}")

    # ponytail: local vertical remap of reconstructed tips; replace with calibrated assets
    # if any chair lacks four clearly separate feet or the remap is too large.
    foot_report = []
    z = chair.vertices[:, 2].copy()
    for foot in feet:
        ids = (component[vertex_to_point] == foot) & low[vertex_to_point]
        min_z = float(z[ids].min())
        if min_z > .035 or min_z >= cutoff:
            raise ValueError(f"Chair foot at {min_z:.3f} m requires a mesh repair beyond local grounding")
        chair.vertices[ids, 2] = (z[ids] - min_z) * cutoff / (cutoff - min_z)
        tip = chair.vertices[ids][np.argmin(chair.vertices[ids, 2])]
        foot_report.append({"tip_xyz_m": tip.tolist(), "local_lowering_mm": min_z * 1000,
                            "tip_vertex_count": int(ids.sum())})

    final_pivot, final_normal, seat_samples = chair_seat_plane(chair, np.r_[pivot[:2], seat_z])
    return {
        "source_frame": int(patch["frame"]),
        "rigid_rotation_deg": float(np.degrees(angle)),
        "rigid_vertical_translation_mm": -lowest * 1000,
        "final_seat_tilt_deg": float(np.degrees(np.arccos(np.clip(final_normal[2], -1., 1.)))),
        "final_seat_height_m": float(final_pivot[2]),
        "seat_ray_samples": seat_samples,
        "foot_repair_cutoff_z_m": cutoff,
        "feet": foot_report,
    }

def patchmap():
 d=json.loads((root/"t3-anchor-audit-luna-high/contact_patches.json").read_text());p={int(x["frame"]):x for x in d["patches"]}
 d=json.loads(Path(__file__).resolve().with_name("source_wood_contact_patches.json").read_text());p.update({int(x["frame"]):x for x in d["patches"]})
 return p
source_manifest=json.loads((src/"stage5_contact_manifest.json").read_text())
p=patchmap()
p[0]=json.loads((src/"source_F000_contact.json").read_text())
base=load(src/"final_scene_stage5_contact_F000.glb")
table_alignment=align_table_to_initial_contact(base["table_0"],p[0])
wood=base["wooden chair_0"];wood.apply_translation([.01,-.065,0]);floorw=float(wood.bounds[0,2]);wood.vertices[:,2]=floorw+.991767008954097*(wood.vertices[:,2]-floorw)
chairs = {name: align_chair_to_floor(base[name+"_0"], p[frame])
          for name, frame in [("wooden chair", 198), ("white plastic chair", 588)]}
static_report={"table_support_alignment":table_alignment,"wooden_chair_xy_translation_m":[.01,-.065],"wooden_chair_z_scale_about_floor":.991767008954097,"chair_floor_and_seat_alignment":chairs}
metrics=[]
for f,sup in [(0,"table"),(12,"table"),(198,"wooden chair"),(588,"white plastic chair")]:
 scene=load(src/f"final_scene_stage5_contact_F{f:03d}.glb")
 o={k:v.copy() for k,v in base.items()}
 bottle=scene["plastic bottle_0"].copy()
 n=np.array([0.,0.,1.])
 pre=gaps(bottle,o[sup+"_0"],n);gg=pre["gaps"]
 if f==0 and (not gg or pre["hits"] < .8*pre["sampled"]):
  raise ValueError("Original F0 bottle position has no reliable table support in the shared scene")
 shift=.001-min(gg) if gg else 0.
 bottle.apply_translation(n*shift);post=gaps(bottle,o[sup+"_0"],n);g=post["gaps"]
 clearance={"samples":post["sampled"],"hits":post["hits"],"hit_ratio":post["hits"]/max(1,post["sampled"]),"signed_clearance_mm_min":None if not g else min(g)*1000,"p05":None if not g else float(np.quantile(g,.05)*1000),"median":None if not g else float(np.median(g)*1000),"p95":None if not g else float(np.quantile(g,.95)*1000)}
 status="PASS local mesh contact" if post["hits"]>=.8*post["sampled"] and g and min(g)>=-0.001 and np.quantile(g,.95)<=.02 else "FAIL source-contact proxy / residual geometry mismatch"
 o["plastic bottle_0"]=bottle;fn=f"final_scene_stage5_shared_F{f:03d}.glb";save(o,out/fn)
 metrics.append({"frame":f,"support":sup,"bottle_normal_offset_mm_to_remove_penetration":shift*1000,"pre_adjustment_signed_clearance_mm":None if not gg else {"min":min(gg)*1000,"median":float(np.median(gg)*1000),"p95":float(np.quantile(gg,.95)*1000)},"post_adjustment":clearance,"verdict":status,"glb":fn})
# Held-out exact frame anchors: test measured source contact point against shared static support mesh.
held=[]
for f,sup in [(180,"wooden chair"),(184,"wooden chair"),(591,"white plastic chair")]:
 q=p[f];n=np.asarray(q["plane_normal_room"],float);n/=np.linalg.norm(n)
 if n[2]<0:n=-n
 point=np.asarray(q["bottle_points_near_plane_center_room_m"]);m=base[sup+"_0"];ts=top_intersections(m.vertices[m.faces],m.face_normals,point,n)
 held.append({"frame":f,"support":sup,"observed_contact_room_m":point.tolist(),"signed_gap_to_nearest_local_support_triangle_mm":None if not ts else min(ts,key=abs)*1000,"triangle_hits":len(ts),"verdict":"PASS within 15mm" if ts and abs(min(ts,key=abs))<=.015 else "FAIL"})
report={"method":"All snapshots share the same static furniture. Each chair is rigidly leveled using its local seat mesh and grounded, then only its four reconstructed foot tips are adjusted to meet z=0. Bottle contact uses world-vertical triangle rays and a 1 mm minimum gap.","initial_source_frame":0,"initial_scene":"final_scene_stage5_shared_F000.glb","visible_floor_node":"floor_0","shared_static_transforms":static_report,"states":metrics,"held_out_source_contact_checks":held,"limits":["Source depth/point maps are model estimates. World gravity is normalized to z-down; camera gravity and absolute scale remain unverified.","Chair foot repair changes only lower mesh vertices and does not calibrate source camera pose.","Bottle mesh render scale remains larger than source mask; no guessed scaling applied."]}
(out/"shared_static_report.json").write_text(json.dumps(report,indent=2)+"\n")
initial_glb = out / report["initial_scene"]
hierarchy = {
    "world_up": "z",
    "floor": source_manifest["floor"],
    "static_supports": source_manifest["static_supports"],
    "source_relations": source_manifest["source_relations"],
    "initial_source_frame": 0,
    "initial_scene": initial_glb.name,
    "initial_scene_sha256": hashlib.sha256(initial_glb.read_bytes()).hexdigest(),
    "stage3_glb_sha256": source_manifest["input_sha256"],
    "dynamic_instances": ["plastic bottle_0"],
    "observed_support_states": [
        {"source_frame": row["frame"], "supported": "plastic bottle_0",
         "supporter": row["support"] + "_0", "geometry_verdict": row["verdict"]}
        for row in metrics
    ],
}
(out / "support_hierarchy.json").write_text(json.dumps(hierarchy, indent=2) + "\n")
print(json.dumps(report, indent=2))


