#!/usr/bin/env python3
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import sapien.core as sapien
import trimesh
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation

parser=argparse.ArgumentParser(description="Diagnostic-only R1 wheel-to-floor clearance and base-z offset check.")
parser.add_argument("--root",type=Path,default=Path.cwd())
parser.add_argument("--station",type=Path,default=Path("outputs/experiments/observed-hand-object-20261204/wood-station-20261205/station-exact.json"))
parser.add_argument("--package",type=Path,default=Path("inputs/frozen/chairbottle/package"))
parser.add_argument("--out",type=Path,default=Path("outputs/experiments/observed-hand-object-20261204/wood-normal-20261205/floor/wheel_base_offset.json"))
args=parser.parse_args()
ROOT=args.root.resolve()
def resolve(p): return p if p.is_absolute() else ROOT/p
STATION=resolve(args.station); PKG=resolve(args.package); OUT=resolve(args.out)
sys.path[:0]=[str(ROOT/"pipeline/shared"),str(ROOT/"pipeline/agent3/stage0"),str(ROOT/"pipeline/agent3/stage2")]
from cb_large_range_sim import _build_scene,bp,rg
from replay_multicontact import add_supports,resolved_supports

station=json.loads(STATION.read_text()); geom=json.loads((PKG/"geometry.json").read_text())
sel=station["selected"]; world=np.asarray(sel["world_se2"],float)
yaw=Rotation.from_quat(np.asarray(rg.R1_BASE_Q)[[1,2,3,0]]).as_euler("xyz")[2]
base_rel=np.r_[world[:2]-np.asarray(rg.R1_BASE_P[:2],float),world[2]-yaw]
targets={n:float(v) for n,v in zip(station["joint_names"],sel["waypoints"][-1]["q_rad"])}
urdf=ET.parse(bp.R1_URDF).getroot()

def matrix_from_origin(node):
    m=np.eye(4)
    if node is not None:
        xyz=np.fromstring(node.get("xyz","0 0 0"),sep=" ")
        rpy=np.fromstring(node.get("rpy","0 0 0"),sep=" ")
        m[:3,:3]=Rotation.from_euler("xyz",rpy).as_matrix()
        m[:3,3]=xyz
    return m

def local_vertices(geometry):
    item=next(iter(geometry))
    if item.tag=="mesh":
        filename=item.get("filename","")
        rel=filename.replace("./","")
        path=(Path(bp.R1_URDF).parent/rel).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        vertices=np.asarray(trimesh.load(str(path),force="mesh",process=False).vertices,float)
        scale=item.get("scale")
        if scale: vertices*=np.fromstring(scale,sep=" ")
        return vertices, str(path)
    if item.tag=="box":
        size=np.fromstring(item.get("size"),sep=" ")/2
        return np.array([[x,y,z] for x in (-size[0],size[0]) for y in (-size[1],size[1]) for z in (-size[2],size[2])]), "box"
    raise ValueError("Unhandled robot collision geometry: "+item.tag)

def configure(delta_z):
    scene,robot=_build_scene(planar_base=False)
    base=bp.se2_pose(*base_rel)
    robot.set_root_pose(sapien.Pose(p=np.asarray(base.p,float)+[0,0,delta_z],q=base.q))
    q=np.asarray(robot.get_qpos(),float).copy()
    for i,j in enumerate(robot.get_active_joints()):
        if j.get_name() in targets: q[i]=targets[j.get_name()]
    robot.set_qpos(q); robot.set_qvel(np.zeros_like(q))
    mat=scene.create_physical_material(1.,.9,0.)
    add_supports(scene,resolved_supports(PKG,geom["supports"]),mat,float(geom.get("support_height_m",.045)))
    return scene,robot

def collider_minima(robot):
    result={}
    for link_xml in urdf.findall("link"):
        name=link_xml.get("name")
        link=robot.find_link_by_name(name)
        if link is None: continue
        Twl=link.get_entity_pose().to_transformation_matrix()
        zmins=[]
        for collision in link_xml.findall("collision"):
            verts,asset=local_vertices(collision.find("geometry"))
            T=Twl@matrix_from_origin(collision.find("origin"))
            world_vertices=(T[:3,:3]@verts.T).T+T[:3,3]
            zmins.append({"asset":asset,"z_min_m":float(world_vertices[:,2].min()),"z_max_m":float(world_vertices[:,2].max())})
        if zmins: result[name]={"z_min_m":min(x["z_min_m"] for x in zmins),"parts":zmins}
    return result

def run(delta_z):
    scene,robot=configure(delta_z)
    minima=collider_minima(robot)
    wheel_start={k:v["z_min_m"] for k,v in minima.items() if k.startswith("wheel_motor_link")}
    nonwheel={k:v["z_min_m"] for k,v in minima.items() if not k.startswith("wheel_motor_link")}
    root0=np.asarray(robot.get_root_pose().p,float)
    link_names={l.get_name() for l in robot.get_links()}
    ground={}
    robot_chair=0
    for _ in range(5):
        scene.step()
        for c in scene.get_contacts():
            names=[b.get_entity().get_name() for b in c.bodies]
            if "wooden_chair" in names and any(n in link_names for n in names): robot_chair+=len(c.points)
            if "ground" not in names: continue
            link=next((n for n in names if n in link_names),None)
            if not link: continue
            row=ground.setdefault(link,{"z":[],"sep":[],"normal_impulse":[],"impulse_norm":[],"points":0})
            for point in c.points:
                row["points"]+=1; row["z"].append(float(point.position[2])); row["sep"].append(float(point.separation))
                row["normal_impulse"].append(abs(float(np.dot(point.impulse,point.normal))))
                row["impulse_norm"].append(float(np.linalg.norm(point.impulse)))
    root1=np.asarray(robot.get_root_pose().p,float)
    contacts={k:{"points_over_5_steps":v["points"],"point_z_m":[min(v["z"]),max(v["z"])],
      "separation_mm":[min(v["sep"])*1000,max(v["sep"])*1000],
      "normal_impulse_sum_Ns":sum(v["normal_impulse"]),"impulse_norm_sum_Ns":sum(v["impulse_norm"]),
      "max_point_impulse_Ns":max(v["impulse_norm"])} for k,v in ground.items()}
    return {"root_position_before_m":root0.tolist(),"root_position_after_5_steps_m":root1.tolist(),
      "root_translation_mm":float(np.linalg.norm(root1-root0)*1000),
      "collision_minima":{"wheel_mesh_min_z_m":wheel_start,
        "lowest_nonwheel_link":min(nonwheel,key=nonwheel.get),"lowest_nonwheel_z_m":min(nonwheel.values())},
      "wheel_mesh_min_z_m":wheel_start,"ground_contacts":contacts,"robot_wood_contact_points":robot_chair}

baseline=run(0.)
wheel_min=min(baseline["wheel_mesh_min_z_m"].values())
correction=-wheel_min
corrected=run(correction)
OUT.parent.mkdir(parents=True,exist_ok=True)
payload={"diagnostic_only":True,"no production/config/IK changes":True,
 "asset_derived_base_z_delta_m":correction,"asset_derived_base_z_delta_mm":correction*1000,
 "calibration_rule":"Delta z = -minimum world-z vertex of the three frozen R1 wheel collision STL meshes at the unchanged station pose; no sample tuning.",
 "ground_z_m":0.,"baseline":baseline,"candidate_offset":corrected,
 "candidate_any_robot_collision_below_ground_mm":max(0.,-min([*corrected["wheel_mesh_min_z_m"].values(),corrected["collision_minima"]["lowest_nonwheel_z_m"]])*1000),
 "candidate_wheel_min_z_m":min(corrected["wheel_mesh_min_z_m"].values())}
OUT.write_text(json.dumps(payload,indent=2)+"\n")
with OUT.with_suffix(".csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(("case","wheel_link","mesh_min_z_m","contact_points","contact_z_min_m","contact_z_max_m",
      "separation_min_mm","separation_max_mm","normal_impulse_sum_Ns","impulse_norm_sum_Ns","max_point_impulse_Ns"))
    for label,case in (("baseline",baseline),("asset_derived_offset",corrected)):
        for link,zmin in case["wheel_mesh_min_z_m"].items():
            c=case["ground_contacts"].get(link,{})
            if c: w.writerow((label,link,zmin,c["points_over_5_steps"],c["point_z_m"][0],c["point_z_m"][1],
              c["separation_mm"][0],c["separation_mm"][1],c["normal_impulse_sum_Ns"],c["impulse_norm_sum_Ns"],c["max_point_impulse_Ns"]))
print(json.dumps(payload,indent=2))
