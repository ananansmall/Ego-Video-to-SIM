#!/usr/bin/env python3
"""Isolated full-R1 SAPIEN collision preflight and optional free-bottle lift."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import sapien.core as sapien
import trimesh
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
STAGE=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/stage0-replay")
URDF=Path("/cto_studio/linzhengan/3d_ws/Ego-Video-to-SIM/libs/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf")
PAD_FWD=.0369
MASS=.08
DT=1/250


def inputs():
    with np.load(HERE/"D_geometry_contact_target.npz",allow_pickle=False) as z:
        frames=z["src_frames"].astype(int).tolist()
        t={k:z[k] for k in z.files}
    warm={int(r["source_frame"]):r for r in csv.DictReader((HERE/"warm_geometry_joints.csv").open())}
    cold={int(r["source_frame"]):r for r in csv.DictReader((HERE/"cold_solved_joints.csv").open())}
    with np.load(HERE/"hull_opening.npz",allow_pickle=False) as z:
        hf=z["source_frames"].astype(int)
        grip=z["grip"].astype(float)
    openings={int(f):grip[i] for i,f in enumerate(hf)}
    if frames!=[4326,4338] or set(frames)!=set(warm) or set(frames)!=set(cold) or set(frames)!=set(openings):
        raise ValueError("D trace, cold/warm joint rows, and hull openings must align at F4326/F4338")
    return t,cold,warm,openings


def Tpose(T):
    q=Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]
    return sapien.Pose(p=T[:3,3],q=q)


def bottle_vertices_world(T,mesh):
    return mesh.vertices@T[:3,:3].T+T[:3,3]


def add_stand(scene,mesh,T,gap=.001):
    v=bottle_vertices_world(T,mesh)
    lo,hi=v.min(0),v.max(0)
    top=float(lo[2]-gap)
    b=scene.create_actor_builder()
    mat=scene.create_physical_material(.5,.5,0.)
    b.set_physx_body_type("static")
    b.add_box_collision(half_size=[max(.07,(hi[0]-lo[0])/2+.04),max(.07,(hi[1]-lo[1])/2+.04),.01],material=mat)
    a=b.build(name="file015_diagnostic_stand")
    a.set_pose(sapien.Pose(p=[float((lo[0]+hi[0])/2),float((lo[1]+hi[1])/2),top-.01]))
    return a,top


def add_bottle(scene,hull,T,mode="kinematic"):
    mat=scene.create_physical_material(.5,.5,0.)
    b=scene.create_actor_builder()
    b.set_physx_body_type(mode)
    b.add_convex_collision_from_file(str(hull),material=mat)
    actor=b.build(name="file015_bottle")
    actor.set_pose(Tpose(T))
    comp=next(c for c in actor.get_components() if hasattr(c,"get_linear_velocity"))
    if mode=="dynamic":
        comp.mass=MASS
    return actor


def contact_rows(scene):
    rows=[]
    for c in scene.get_contacts():
        names=sorted(b.get_entity().get_name() for b in c.bodies)
        if "file015_bottle" not in names:
            continue
        impulses=[float(np.linalg.norm(np.asarray(p.impulse,dtype=float))) for p in c.points]
        rows.append({"bodies":names,"points":len(impulses),"impulse_sum_Ns":sum(impulses),
                     "impulse_max_Ns":max(impulses,default=0.)})
    return rows


def setup_pose(trace,coldrow,warmrow,opening,frame,mode):
    sys.path.insert(0,str(STAGE))
    from stage0_render import _build_scene, base_pose, rg
    scene,robot=_build_scene()
    i=int(np.flatnonzero(trace["src_frames"]==frame)[0])
    base=trace["base_se2"][i].astype(float)
    robot.set_root_pose(base_pose(*base))
    joints=robot.get_active_joints()
    names={j.get_name():k for k,j in enumerate(joints)}
    q=robot.get_qpos().copy()
    for k,v in enumerate(rg.R1_LEFT_START,1):
        q[names[f"left_arm_joint{k}"]]=v
    for k,v in enumerate(rg.R1_RIGHT_PARK,1):
        q[names[f"right_arm_joint{k}"]]=v
    armrow=coldrow if mode=="cold_solved" else warmrow
    for k in range(1,7):
        q[names[f"right_arm_joint{k}"]]=float(armrow[f"right_arm_joint_{k}_rad"])
    if mode=="cold_solved":
        torso_row=coldrow
    elif mode=="warm_solved":
        torso_row=warmrow
    else:
        torso_row=None
    for k in range(1,5):
        q[names[f"torso_joint{k}"]]=0. if torso_row is None else float(torso_row[f"torso_joint_{k}_rad"])
    for k in range(1,3):
        q[names[f"right_gripper_finger_joint{k}"]]=float(opening[k-1])
        q[names[f"left_gripper_finger_joint{k}"]]=0.
    robot.set_qpos(q)
    if hasattr(robot,"set_qvel"):
        robot.set_qvel(np.zeros_like(robot.get_qvel()))
    for k,j in enumerate(joints):
        j.set_drive_property(stiffness=1000.,damping=200.)
        j.set_drive_target(float(q[k]))
    return scene,robot,names,q,base,i,rg


def pad_pose(robot):
    T=robot.find_link_by_name("right_gripper_link").get_entity_pose().to_transformation_matrix()
    T=T.copy()
    T[:3,3]+=PAD_FWD*T[:3,0]
    return T


def pose_error(actual,target):
    mm=float(np.linalg.norm(actual[:3,3]-target[:3,3])*1000.)
    deg=float(np.degrees(Rotation.from_matrix(target[:3,:3].T@actual[:3,:3]).magnitude()))
    return mm,deg


def run_preflight(trace,cold,warm,openings,hull,mesh):
    sys.path.insert(0,str(STAGE))
    rows=[]
    for frame in (4326,4338):
        coldrow=cold[frame]
        warmrow=warm[frame]
        i=int(np.flatnonzero(trace["src_frames"]==frame)[0])
        objT=trace["T_world_object"][i].copy()
        target=trace["T_world_pad"][i].copy()
        stand_bottom=float(bottle_vertices_world(objT,mesh)[:,2].min()-.001)
        for mode in ("cold_solved","warm_solved","warm_arm_neutral_torso"):
            scene,robot,names,q,base,i,rg=setup_pose(trace,coldrow,warmrow,openings[frame],frame,mode)
            add_stand(scene,mesh,objT,gap=.001)
            bottle=add_bottle(scene,hull,Tpose(objT).to_transformation_matrix(),"kinematic")
            robot.set_qf(robot.compute_passive_force(gravity=True,coriolis_and_centrifugal=True))
            scene.step()
            actual=pad_pose(robot)
            pe,oe=pose_error(actual,target)
            rows.append({"source_frame":frame,"variant":mode,
                "base_se2":base.tolist(),"torso_command_rad":[float(robot.get_qpos()[names[f"torso_joint{k}"]]) for k in range(1,5)],
                "cold_ik_seed_source":coldrow["ik_seed_source"],
                "cold_torso_csv_rad":[float(coldrow[f"torso_joint_{k}_rad"]) for k in range(1,5)],
                "warm_torso_csv_rad":[float(warmrow[f"torso_joint_{k}_rad"]) for k in range(1,5)],
                "finger_opening_m":np.asarray(openings[frame]).tolist(),
                "pad_position_error_mm":pe,"pad_orientation_error_deg":oe,
                "bottle_bottom_world_z_m":stand_bottom+.001,"contact_pairs":contact_rows(scene),
                "post_step_joint_positions":{n:float(robot.get_qpos()[idx]) for n,idx in names.items()
                    if n.startswith(("right_arm_joint","torso_joint","right_gripper_finger_joint"))}})
    return {"scope":"SAPIEN full stock R1 collision articulation; kinematic collision hull at exact D source object pose on a diagnostic stand; one physics step per cold/warm/torso-ablation pose; contact preflight only.",
      "engine":"SAPIEN PhysX through robotwin_curobo environment","source_frames":[4326,4338],
      "bottle_is_kinematic_for_preflight":True,"bottle_mass_kg_if_dynamic":MASS,
      "pad_forward_m":PAD_FWD,"timestep_s":DT,"rows":rows}


def bilateral_contact(rows):
    touched=set()
    for row in rows:
        if row["impulse_sum_Ns"]>1e-8:
            touched.update(n for n in row["bodies"] if n in ("right_gripper_finger_link1","right_gripper_finger_link2"))
    return touched=={"right_gripper_finger_link1","right_gripper_finger_link2"}


def run_lift(trace,warm,openings,hull,mesh,out):
    import sys
    sys.path.insert(0,str(STAGE))
    from stage0_render import _build_scene,base_pose,build_joint_indices,solve_arm,rg,bp
    frame=4326
    row=warm[frame]
    i=int(np.flatnonzero(trace["src_frames"]==frame)[0])
    objT=trace["T_world_object"][i].copy()
    target=trace["T_world_pad"][i].copy()
    scene,robot=_build_scene()
    joints=robot.get_active_joints()
    names={j.get_name():k for k,j in enumerate(joints)}
    robot.set_root_pose(base_pose(*trace["base_se2"][i]))
    q=robot.get_qpos().copy()
    for k,v in enumerate(rg.R1_LEFT_START,1): q[names[f"left_arm_joint{k}"]]=v
    for k,v in enumerate(rg.R1_RIGHT_PARK,1): q[names[f"right_arm_joint{k}"]]=v
    for k in range(1,5): q[names[f"torso_joint{k}"]]=float(row[f"torso_joint_{k}_rad"])
    for k in range(1,7): q[names[f"right_arm_joint{k}"]]=float(row[f"right_arm_joint_{k}_rad"])
    for k in range(1,3):
        q[names[f"right_gripper_finger_joint{k}"]]=.045
        q[names[f"left_gripper_finger_joint{k}"]]=0.
    robot.set_qpos(q)
    if hasattr(robot,"set_qvel"): robot.set_qvel(np.zeros_like(robot.get_qvel()))
    for k,j in enumerate(joints):
        j.set_drive_property(stiffness=1000.,damping=200.)
        j.set_drive_target(float(q[k]))
    stand,top=add_stand(scene,mesh,objT,gap=.001)
    bottle=add_bottle(scene,hull,objT,"dynamic")
    rg.step_sim(scene,robot,150)
    settle=contact_rows(scene)
    finger_ids=[names[f"right_gripper_finger_joint{k}"] for k in range(1,3)]
    finger_links=[f"right_gripper_finger_link{k}" for k in range(1,3)]
    grip=np.full(2,.045)
    nominal=np.asarray(openings[frame],float)
    required=MASS*9.81/(2*.5)*1.2
    normal=np.zeros(2)
    stable=0
    close_records=[]
    for step in range(500):
        if step < 200:
            grip=np.maximum(nominal, grip-.05*DT)
        else:
            wanting=normal<required
            grip=np.maximum(nominal-.003,grip-.006*DT*wanting)
        for idx, value in zip(finger_ids,grip):
            joints[idx].set_drive_target(float(value))
        rg.step_sim(scene,robot,1)
        cs=contact_rows(scene)
        normal[:]=0.
        for contact in scene.get_contacts():
            pair={body.get_entity().get_name() for body in contact.bodies}
            if "file015_bottle" not in pair:
                continue
            for i,name in enumerate(finger_links):
                if name in pair:
                    normal[i]+=sum(abs(float(np.dot(p.normal,p.impulse))) for p in contact.points)/DT
        if max(normal)>3:
            raise RuntimeError(f"Bench pinch cap exceeded: {normal}")
        stable=stable+1 if min(normal)>=required else 0
        close_records.append({"step":step,"contacts":cs,"finger_normal_N":normal.tolist(),
          "finger_command_m":grip.tolist(),"bottle_position_m":bottle.get_pose().p.tolist(),
          "bottle_pose":bottle.get_pose().to_transformation_matrix().tolist(),"robot_qpos":robot.get_qpos().tolist()})
        if stable>=20:
            break
    if stable<20:
        (out/"preload_timeout.json").write_text(json.dumps(close_records,indent=2))
        raise RuntimeError(f"Stable pinch was not reached: {normal}")
    T_closed=bottle.get_pose().to_transformation_matrix()
    pad_closed=pad_pose(robot)
    rel0=np.linalg.solve(pad_closed,T_closed)
    arm,torso,_,_=build_joint_indices(robot)
    selected=np.asarray(arm+torso,dtype=int)
    limits=np.vstack((bp._limits("right"),[joints[idx].get_limits()[0] for idx in torso]))
    limits[6:,0]=np.maximum(limits[6:,0],-.25); limits[6:,1]=np.minimum(limits[6:,1],.25)
    neutral=np.r_[np.asarray(rg.R1_RIGHT_PARK,dtype=float),np.zeros(4)]
    lift_target=pad_closed.copy(); lift_target[:3,3]+=np.array([0.,0.,.05])
    warm_seed=np.asarray([float(row[f"right_arm_joint_{k}_rad"]) for k in range(1,7)]+
                         [float(row[f"torso_joint_{k}_rad"]) for k in range(1,5)])
    qsave=robot.get_qpos().copy(); vsave=robot.get_qvel().copy() if hasattr(robot,"get_qvel") else None
    q_lift,pos_m,angle_rad,source=solve_arm(robot,selected,(lift_target[:3,3],lift_target[:3,:3]),
                                            warm_seed,neutral,limits)
    robot.set_qpos(qsave)
    if vsave is not None: robot.set_qvel(vsave)
    lift_feasible=bool(pos_m<=.03 and angle_rad<=.5)
    motion_records=[]
    if lift_feasible:
        start=np.asarray([robot.get_qpos()[idx] for idx in selected])
        finger_ids=[names[f"right_gripper_finger_joint{k}"] for k in range(1,3)]
        import ruckig
        speed=ruckig.InputParameter(1)
        speed.current_position=[0.]
        speed.target_position=[1.]
        speed.max_velocity=[1.75]
        speed.max_acceleration=[6.]
        speed.max_jerk=[60.]
        speed.minimum_duration=1.2
        phase=ruckig.Trajectory(1)
        status=ruckig.Ruckig(1,DT).calculate(speed,phase)
        if status != ruckig.Result.Working or not np.isclose(phase.duration,1.2):
            raise RuntimeError(f"Unmatched Ruckig comparison time: {status} {phase.duration}")
        for step in range(500):
            position, rate, _=phase.at_time(min((step+1)*DT,phase.duration))
            alpha=position[0]
            velocity=rate[0]*(q_lift-start)
            tgt=start*(1-alpha)+q_lift*alpha
            for idx,val,v in zip(selected,tgt,velocity):
                joints[idx].set_drive_target(float(val))
                joints[idx].set_drive_velocity_target(float(v))
            for idx,val in zip(finger_ids,grip):
                joints[idx].set_drive_target(float(val))
            rg.step_sim(scene,robot,1)
            cs=contact_rows(scene)
            Tobj=bottle.get_pose().to_transformation_matrix()
            Tpad=pad_pose(robot)
            rel=np.linalg.solve(Tpad,Tobj)
            motion_records.append({"step":step,"contacts":cs,"bottle_pose":Tobj.tolist(),
              "bottle_position_m":Tobj[:3,3].tolist(),"pad_position_m":Tpad[:3,3].tolist(),"robot_qpos":robot.get_qpos().tolist(),
              "relative_position_drift_mm":float(np.linalg.norm(rel[:3,3]-rel0[:3,3])*1000.),
              "relative_rotation_drift_deg":float(np.degrees(Rotation.from_matrix(rel0[:3,:3].T@rel[:3,:3]).magnitude())),
              "stand_contact":any("file015_diagnostic_stand" in x["bodies"] for x in cs)})
    Tfinal=bottle.get_pose().to_transformation_matrix()
    Tpad_final=pad_pose(robot)
    records=motion_records
    bilateral_steps=sum(bilateral_contact(r["contacts"]) for r in records)
    report={"scope":"one F4326 full stock R1 dynamic close and +5 cm IK lift on a small diagnostic stand; no rack geometry or object attachment.",
      "engine":"SAPIEN PhysX","source_frame":frame,"fixed_base_se2":trace["base_se2"][i].astype(float).tolist(),"bottle_joint":"free dynamic actor, not welded","bottle_mass_kg":MASS,
      "timestep_s":DT,"diagnostic_stand_top_world_z_m":top,"finger_opening_target_m":np.asarray(openings[frame]).tolist(),
      "settle_contact_pairs":settle,"close_steps":len(close_records),"close_bilateral_steps":sum(bilateral_contact(r["contacts"]) for r in close_records),
      "lift_target_position_delta_m":[0.,0.,.05],"lift_ik_position_error_mm":pos_m*1000.,
      "lift_ik_orientation_error_deg":float(np.degrees(angle_rad)),"lift_ik_seed_source":source,"lift_feasible":lift_feasible,
      "lift_steps":len(motion_records),"lift_bilateral_contact_steps":bilateral_steps,
      "object_world_motion_m_from_post_close":(Tfinal[:3,3]-T_closed[:3,3]).tolist(),
      "final_bottle_world_position_m":Tfinal[:3,3].tolist(),
      "maximum_relative_translation_drift_mm":max([r["relative_position_drift_mm"] for r in records],default=0.),
      "maximum_relative_rotation_drift_deg":max([r["relative_rotation_drift_deg"] for r in records],default=0.),
      "final_relative_translation_drift_mm":float(np.linalg.norm(np.linalg.solve(Tpad_final,Tfinal)[:3,3]-rel0[:3,3])*1000.),
      "final_stand_contact":bool(records and records[-1]["stand_contact"]),
      "results_path":str((out/"lift_result.json").resolve())}
    (out/"lift_trace.json").write_text(json.dumps({"close":close_records,"lift":motion_records},indent=2)+"\n")
    (out/"lift_result.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=("preflight","lift"),default="preflight")
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    trace,cold,warm,openings=inputs()
    hull=HERE/"bottle_collision_hull.obj"
    mesh=trimesh.load(hull,force="mesh",process=False)
    if a.mode=="preflight":
        report=run_preflight(trace,cold,warm,openings,hull,mesh)
        report["sha256"]={"urdf":hashlib.sha256(URDF.read_bytes()).hexdigest(),
          "collision_hull":hashlib.sha256(hull.read_bytes()).hexdigest(),
          "D_trace":hashlib.sha256((HERE/"D_geometry_contact_target.npz").read_bytes()).hexdigest()}
        (a.out/"preflight.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report,indent=2))
    else:
        run_lift(trace,warm,openings,hull,mesh,a.out)


if __name__=="__main__": main()
