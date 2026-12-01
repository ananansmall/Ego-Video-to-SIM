#!/usr/bin/env python3
"""Static pose readback of R1/support contact links on the common-pass collision rows."""
import json
import sys
from pathlib import Path
import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[5]
OUT=Path(__file__).resolve().parent
PACKAGE=OUT/"package-world-base-v2"
TRACE=OUT/"physics-whole-body-seat/multicontact_trace.npz"
sys.path.insert(0,str(ROOT/"scripts"))
sys.path.insert(0,str(ROOT/"examples/r1_multicontact"))
import cb_large_range_sim as sim
import replay_multicontact as mc

with np.load(TRACE,allow_pickle=False) as t:
    frames=t["source_frames"].copy()
    qpos=t["q_actual"].copy()
    obj=t["actual_object"].copy()
    selected=np.flatnonzero(t["support_collision_substeps"]>0)
meta=json.loads((PACKAGE/"geometry.json").read_text())
supports=mc.resolved_supports(PACKAGE,meta["supports"])
scene,robot=sim._build_scene(planar_base=True)
material=scene.create_physical_material(1.,.9,0.)
mc.add_supports(scene,supports,material,float(meta.get("support_height_m",.045)))
object_id="headset_case"
body=mc.add_object(scene,PACKAGE,object_id,meta["objects"][object_id],obj[0],material)
links={link.entity.get_name() for link in robot.get_links()}
records=[]
for i in selected:
    robot.set_root_pose(sapien.Pose())
    robot.set_qpos(qpos[i])
    if hasattr(robot,"set_qvel"):
        robot.set_qvel(np.zeros_like(robot.get_qvel()))
    for joint,value in zip(robot.get_active_joints(),qpos[i]):
        joint.set_drive_target(float(value))
    pose=obj[i]
    body.set_pose(sapien.Pose(p=pose[:3,3],q=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]))
    if hasattr(body,"set_velocity"):
        body.set_velocity(np.zeros(3))
    if hasattr(body,"set_angular_velocity"):
        body.set_angular_velocity(np.zeros(3))
    scene.step()
    pairs=[]
    for contact in scene.get_contacts():
        a,b=(x.get_entity().get_name() for x in contact.bodies)
        if (a in links and b in supports) or (b in links and a in supports):
            impulse=sum(float(np.linalg.norm(p.impulse)) for p in contact.points)
            if impulse>1e-6:
                pairs.append({"robot_link":a if a in links else b,
                              "support":b if a in links else a,
                              "impulse_norm_sum_ns":impulse,
                              "point_count":len(contact.points)})
    records.append({"source_frame":int(frames[i]),"pairs":pairs})
summary={"method":"Reset to the recorded actual qpos/object pose for each flagged video row, zero velocities, step once, and record positive robot-support contact pairs. Static pose readback; not a second trajectory replay.",
         "rows_checked":len(records),
         "records":records,
         "unique_robot_links":sorted({p["robot_link"] for r in records for p in r["pairs"]}),
         "unique_supports":sorted({p["support"] for r in records for p in r["pairs"]})}
(OUT/"support_collision_link_audit.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
