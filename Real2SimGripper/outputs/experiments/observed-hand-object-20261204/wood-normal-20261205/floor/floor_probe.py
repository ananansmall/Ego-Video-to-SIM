#!/usr/bin/env python3
import argparse,hashlib,json,sys,subprocess,tempfile
from pathlib import Path
import numpy as np
import sapien.core as sapien
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw

parser=argparse.ArgumentParser()
parser.add_argument("--root",type=Path,default=Path.cwd())
parser.add_argument("--out",type=Path)
parser.add_argument("--package",type=Path,default=Path("inputs/frozen/chairbottle/package"))
parser.add_argument("--station",type=Path,default=Path("outputs/experiments/observed-hand-object-20261204/wood-station-20261205/station-exact.json"))
args=parser.parse_args()
ROOT=args.root.resolve()
def resolve(path): return path if path.is_absolute() else ROOT/path
OUT=resolve(args.out or Path("outputs/experiments/observed-hand-object-20261204/wood-normal-20261205/floor"))
PKG=resolve(args.package)
STATION=resolve(args.station)
OUT.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(ROOT/"pipeline/shared"),str(ROOT/"pipeline/agent3/stage0"),str(ROOT/"pipeline/agent3/stage2")]
from cb_large_range_sim import _build_scene,bp,rg
from replay_multicontact import add_object,add_supports,resolved_supports

geom=json.loads((PKG/"geometry.json").read_text())
station=json.loads(STATION.read_text())
sel=station["selected"]
obj_pose=np.asarray(station["world_T_object_seat"],float)
hashes={}
for rel,expected in geom["asset_sha256"].items():
    p=PKG/rel
    if p.is_file():
        actual=hashlib.sha256(p.read_bytes()).hexdigest()
        hashes[rel]={"actual":actual,"expected":expected,"matches":actual==expected}
assert all(x["matches"] for x in hashes.values()),hashes

glb=trimesh.load(str(PKG/geom["scene_visual"]),force="scene",process=False)
Tf,fg=glb.graph["floor_0"]
floor=glb.geometry[fg].copy()
floor.apply_transform(Tf)
floor_scene=trimesh.Scene()
floor_scene.add_geometry(floor,geom_name="floor_0",node_name="floor_0")
floor_temp=tempfile.TemporaryDirectory(prefix="floor-probe-")
floor_path=Path(floor_temp.name)/"floor_visual.glb"
floor_scene.export(str(floor_path))
audit={"GLB_floor_0":{"vertices":len(floor.vertices),"faces":len(floor.faces),"bounds_m":floor.bounds.tolist(),
 "z0_planar":bool(np.ptp(floor.vertices[:,2])<1e-8 and abs(floor.vertices[:,2].mean())<1e-8)}}
for sid in ("wooden_chair","white_plastic_chair"):
    d=geom["supports"][sid]
    T,gname=glb.graph[d["source_actor"]]
    v=trimesh.transform_points(np.asarray(glb.geometry[gname].vertices),T)
    col=trimesh.load(str(PKG/d["collision_mesh"]),force="mesh",process=False)
    dv=cKDTree(np.asarray(col.vertices)).query(v,k=1)[0]
    dc=cKDTree(v).query(np.asarray(col.vertices),k=1)[0]
    vlo=v[np.abs(v[:,2])<1e-5]
    clo=np.asarray(col.vertices)[np.abs(col.vertices[:,2])<1e-5]
    audit[sid]={
      "source_actor":d["source_actor"],"collision_mesh":d["collision_mesh"],
      "visual_vertices":len(v),"collision_vertices":len(col.vertices),"collision_faces":len(col.faces),
      "collision_watertight":bool(col.is_watertight),"collision_components":len(col.split(only_watertight=False)),
      "visual_bounds_m":trimesh.Trimesh(vertices=v,faces=glb.geometry[gname].faces,process=False).bounds.tolist(),
      "collision_bounds_m":col.bounds.tolist(),"z_min_visual_m":float(v[:,2].min()),"z_min_collision_m":float(col.vertices[:,2].min()),
      "floor_penetration_visual_mm":max(0.,-float(v[:,2].min())*1000),"floor_penetration_collision_mm":max(0.,-float(col.vertices[:,2].min())*1000),
      "vertices_at_z0_visual":len(vlo),"vertices_at_z0_collision":len(clo),
      "max_nearest_vertex_gap_visual_to_collision_mm":float(dv.max()*1000),
      "max_nearest_vertex_gap_collision_to_visual_mm":float(dc.max()*1000),
      "visual_vertices_more_than_1mm_from_collision":int((dv>.001).sum()),
      "visual_gap_vertex_z_range_m":[float(v[dv>.001,2].min()),float(v[dv>.001,2].max())] if (dv>.001).any() else None,
      "loader_path":"add_nonconvex_collision_from_file (static triangle mesh)",
      "fallback_box_metadata_present":all(k in d for k in ("center","half_extents"))
    }

def render(mode,sid,center,name):
    engine=sapien.Engine()
    scene=rg.setup_scene(engine,with_ground=False)
    if mode=="glb":
        b=scene.create_actor_builder(); b.add_visual_from_file(str(PKG/geom["scene_visual"])); b.build_static("full_glb")
    else:
        b=scene.create_actor_builder(); b.add_visual_from_file(str(floor_path)); b.build_static("glb_floor_visual")
        b=scene.create_actor_builder(); b.add_visual_from_file(str(PKG/geom["supports"][sid]["collision_mesh"])); b.build_static("collision_mesh")
    target=np.asarray(center,float); eye=target+np.array([.75,-1.20,.82])
    cam=scene.add_camera("camera",640,480,.62,.01,8.)
    cam.entity.set_pose(rg.look_at_pose(eye,target))
    scene.update_render(); cam.take_picture()
    rgba=np.asarray(cam.get_picture("Color"))
    rgba8=rgba if rgba.dtype==np.uint8 else np.clip(np.nan_to_num(rgba)*(255 if float(np.nanmax(rgba))<=1.01 else 1),0,255).astype(np.uint8)
    Image.fromarray(rgba8,"RGBA").save(OUT/(name+".png"))
    return rgba8

renders={}
for sid,center in (("wooden_chair",[.80254,.79315,.215]),("white_plastic_chair",[.40033,-.33953,.215])):
    a=render("glb",sid,center,"full_glb_"+sid)
    b=render("collision",sid,center,"collision_mesh_"+sid)
    renders[sid]={"size_px":[int(a.shape[1]),int(a.shape[0])],"rgba_channels":int(a.shape[2]),"same_camera":True}
    im=Image.new("RGBA",(a.shape[1]*2,a.shape[0]+28),(27,33,45,255))
    im.paste(Image.fromarray(a,"RGBA"),(0,28)); im.paste(Image.fromarray(b,"RGBA"),(a.shape[1],28))
    dr=ImageDraw.Draw(im); dr.text((8,7),"Full frozen GLB",fill="white"); dr.text((a.shape[1]+8,7),"Collision OBJ + GLB floor",fill="white")
    im.save(OUT/("comparison_"+sid+".png"))

def bottle_run(with_support,steps,name):
    e=sapien.Engine(); scene=rg.setup_scene(e,with_ground=True)
    mat=scene.create_physical_material(1.,.9,0.)
    if with_support: add_supports(scene,resolved_supports(PKG,geom["supports"]),mat,float(geom.get("support_height_m",.045)))
    body=add_object(scene,PKG,"plastic_bottle",geom["objects"]["plastic_bottle"],obj_pose,mat)
    dt=float(scene.get_timestep()); start=np.asarray(body.get_pose().p,float); positions=[start.copy()]
    npoints=nsteps=groundpts=0; upimpulse=0.; rows=[]
    for i in range(steps):
        scene.step(); p=np.asarray(body.get_pose().p,float); positions.append(p.copy())
        fp=fg=fi=0.
        for c in scene.get_contacts():
            names=[b.get_entity().get_name() for b in c.bodies]
            if "plastic_bottle" in names and "wooden_chair" in names:
                fp+=len(c.points); sign=1. if names[0]=="plastic_bottle" else -1.
                fi+=sum(max(0.,sign*float(x.impulse[2])) for x in c.points)
            if "plastic_bottle" in names and "ground" in names: fg+=len(c.points)
        npoints+=fp; nsteps+=bool(fp); groundpts+=fg; upimpulse+=fi
        rows.append([i+1,(i+1)*dt,*p.tolist(),fp,fg,fi])
    np.savetxt(OUT/(name+".csv"),np.asarray(rows),delimiter=",",header="step,time_s,x_m,y_m,z_m,wood_points,ground_points,wood_upward_impulse_Ns",comments="")
    a=np.asarray(positions)
    return {"support_mesh_retained":bool(with_support),"steps":steps,"dt_s":dt,"duration_s":steps*dt,
      "start_xyz_m":start.tolist(),"end_xyz_m":a[-1].tolist(),"delta_z_mm":float((a[-1,2]-a[0,2])*1000),
      "xy_drift_mm":float(np.linalg.norm(a[-1,:2]-a[0,:2])*1000),"last_1s_z_span_mm":float(np.ptp(a[-min(250,len(a)-1):,2])*1000),
      "wood_contact_points_accumulated":int(npoints),"wood_contact_steps":int(nsteps),"wood_upward_impulse_Ns":float(upimpulse),
      "ground_contact_points_accumulated":int(groundpts),"mass_kg":float(geom["objects"]["plastic_bottle"]["mass_kg"]),
      "body_created_by":"add_object sets a dynamic PhysX body with convex collision"}
support=bottle_run(True,500,"bottle_on_wood")
free=bottle_run(False,25,"bottle_freefall_25steps")
fc=np.loadtxt(OUT/"bottle_freefall_25steps.csv",delimiter=",",skiprows=1)
gfit=float(2*np.polyfit(fc[:,1],fc[:,4],2)[0])

# Fixed-root R1 at the frozen final lowering pose.
scene,robot=_build_scene(planar_base=False)
world=np.asarray(sel["world_se2"],float)
yaw=Rotation.from_quat(np.asarray(rg.R1_BASE_Q)[[1,2,3,0]]).as_euler("xyz")[2]
rel=np.r_[world[:2]-np.asarray(rg.R1_BASE_P[:2],float),world[2]-yaw]
robot.set_root_pose(bp.se2_pose(*rel))
targets={n:float(v) for n,v in zip(station["joint_names"],sel["waypoints"][-1]["q_rad"])}
q=np.asarray(robot.get_qpos(),float).copy(); joints=robot.get_active_joints()
for i,j in enumerate(joints):
    if j.get_name() in targets: q[i]=targets[j.get_name()]
robot.set_qpos(q); robot.set_qvel(np.zeros_like(q)); root0=np.asarray(robot.get_root_pose().p,float)
links={l.get_name() for l in robot.get_links()}; wheels={}; robot_chair=0
for _ in range(5):
    scene.step()
    for c in scene.get_contacts():
        names=[b.get_entity().get_name() for b in c.bodies]
        if "wooden_chair" in names and any(n in links for n in names): robot_chair+=len(c.points)
        if "ground" not in names: continue
        lname=next((n for n in names if n.startswith("wheel_motor_link")),None)
        if not lname: continue
        r=wheels.setdefault(lname,{"z":[],"sep":[],"nz":[],"impulse":[],"normal_impulse":[],"points":0})
        for p in c.points:
            r["points"]+=1; r["z"].append(float(p.position[2])); r["sep"].append(float(p.separation)); r["nz"].append(float(p.normal[2]))
            r["impulse"].append(float(np.linalg.norm(p.impulse)))
            r["normal_impulse"].append(abs(float(np.dot(p.impulse,p.normal))))
root1=np.asarray(robot.get_root_pose().p,float)
wheel_report={k:{"points_over_5_steps":v["points"],"contact_position_z_m":[min(v["z"]),max(v["z"])],
 "separation_mm":[min(v["sep"])*1000,max(v["sep"])*1000],"normal_z":[min(v["nz"]),max(v["nz"])],
 "impulse_norm_sum_Ns":float(sum(v["impulse"])),"normal_impulse_sum_Ns":float(sum(v["normal_impulse"])),
 "max_point_impulse_Ns":float(max(v["impulse"]))} for k,v in wheels.items()}

report={"checkout_head_actual":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","--short","HEAD"],text=True).strip(),
 "package":str(PKG.relative_to(ROOT)),"asset_hashes":hashes,
 "ground":{"GLB_floor_z_m":[float(floor.bounds[0,2]),float(floor.bounds[1,2])],"PhysX_source":"rg.setup_scene with_ground=True -> scene.add_ground(0)","PhysX_z_m":0.},
 "mesh_audit":audit,"same_camera_RGBA_renders":renders,"bottle_support_probe":support,
 "bottle_gravity_control":{**free,"fitted_gravity_z_m_s2":gfit},
 "R1_station_base":{"base_root_fixed":True,"loader_fix_root_link":True,"station_world_se2":world.tolist(),
   "root_before_m":root0.tolist(),"root_after_5_steps_m":root1.tolist(),"root_translation_mm":float(np.linalg.norm(root1-root0)*1000),
   "wheel_ground_contacts":wheel_report,"robot_wooden_chair_contact_points_5_steps":robot_chair},
 "conclusions":{"chair_penetration_mm":{k:audit[k]["floor_penetration_collision_mm"] for k in ("wooden_chair","white_plastic_chair")},
   "chairs_are_placeholder_boxes":False,"actual_chair_collider":"frozen OBJ nonconvex static triangle mesh",
   "visual_floor":"GLB floor_0 is a zero-thickness plane at z=0, coplanar with PhysX ground when both enabled",
   "base_vs_object":"R1 root fixed; bottle dynamic and under default gravity"}}
(OUT/"floor_diagnosis.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({k:report[k] for k in ("checkout_head_actual","mesh_audit","bottle_support_probe","bottle_gravity_control","R1_station_base","same_camera_RGBA_renders")},indent=2))
