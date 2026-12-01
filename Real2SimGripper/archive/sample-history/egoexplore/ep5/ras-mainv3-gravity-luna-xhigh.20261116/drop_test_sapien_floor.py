import json, sys, traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import sapien.core as sapien
base=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116")
assets=base/"scene_assets_stage2_final"
flask=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/actual-flask-sam3d-20261112/flask_F509_sam3d_local.glb")
audit=json.load(open(assets/"scene_audit.json"))
scale=float(audit["flask_glb"]["scale_m_per_unit"])
R=Rotation.from_euler("x",90,degrees=True).as_quat()
q=[R[3],R[0],R[1],R[2]]
supports=[
 ("ground",None,np.array([2.,0.]),0.0,0.0),
 ("oven_rack",assets/"table.obj",np.array([0.,.30]),float(audit["rack_slab_top_z"]),.018),
 ("black_countertop",assets/"chair.obj",np.array(audit["black_countertop"]["center_xy"])+np.array(audit["world_shift_xy"]),float(audit["counter_slab_top_z"]),.06)]
result={"physics":"SAPIEN PhysX rigid-body drop, 1/240 s, explicit gravity [0,0,-9.81]","object_mesh":str(flask),"object_scale_m_per_unit":scale,"object_local_up_rotation":"+90 deg about X maps source local +Y to gravity +Z","gravity_floor_z_m":0.0,"scale_caveat":"scale is the previous same-map camera calibration estimate, not independently measured for this gravity transform","cases":[]}
for name,mesh_xy,center_xy,top,thick in supports:
 scene=sapien.Scene(); scene.set_timestep(1/240); scene.physx_system.config.gravity=[0,0,-9.81]
 mat=scene.create_physical_material(.8,.7,0.)
 scene.add_ground(0,render=False,material=mat)
 support=None
 if mesh_xy is not None:
  sb=scene.create_actor_builder(); sb.add_nonconvex_collision_from_file(str(mesh_xy),material=mat); support=sb.build_static(name=name)
 db=scene.create_actor_builder(); db.set_physx_body_type("dynamic"); db.add_convex_collision_from_file(str(flask),scale=(scale,scale,scale),material=mat,density=500); body=db.build(name="flask")
 center_z=top+.26
 body.set_pose(sapien.Pose(p=[float(center_xy[0]),float(center_xy[1]),center_z],q=q))
 trace=[]; first_hit=None
 for step in range(2400):
  scene.step()
  if step%24==0 or step==2399:
   p=np.array(body.get_pose().p,dtype=float)
   trace.append({"time_s":round((step+1)/240,3),"position_m":p.tolist(),"height_above_support_m":float(p[2]-top)})
  if first_hit is None:
   for c in scene.get_contacts():
    names=[x.get_entity().get_name() for x in c.bodies]
    if "flask" in names and name in names:
     first_hit=round((step+1)/240,4); break
 end=body.get_pose()
 final=np.array(end.p,dtype=float)
 contacts=[]
 for c in scene.get_contacts():
  names=[x.get_entity().get_name() for x in c.bodies]
  if "flask" in names: contacts.extend([n for n in names if n!="flask"])
 result["cases"].append({"support":name,"collision_mesh":str(mesh_xy),"support_top_z_m":top,"support_xy":center_xy.tolist(),"slab_thickness_m":thick,"start_center_z_m":center_z,"start_clearance_of_center_m":center_z-top,"first_support_contact_s":first_hit,"final_position_m":final.tolist(),"final_center_height_above_top_m":float(final[2]-top),"final_contacts":sorted(set(contacts)),"body_stayed_above_support_top":bool(final[2]>top),"settled_last_1s_mm":float(np.linalg.norm(np.array(trace[-1]["position_m"])-np.array(trace[-11]["position_m"]))*1000),"trace_0p1s":trace})
 (base/"drop_test_sapien_floor_results.json").write_text(json.dumps(result,indent=2))
 print(json.dumps(result,indent=2))
