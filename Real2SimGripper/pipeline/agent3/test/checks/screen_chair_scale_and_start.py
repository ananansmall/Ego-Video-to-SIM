"""Measure a frozen replay's scene scale and screen the joint first-frame solve."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.spatial.transform import Rotation
import trimesh

from pipeline.agent6.test.checks.replay_issued_drive import r1
from contact_replay_policy import body_support_clearance
from release_clearance import shape_vertices


def screen(package, trace, output):
    meta = json.loads((package/"geometry.json").read_text())
    supports = r1.resolved_supports(package, meta["supports"])
    with np.load(trace) as data:
        seed = data["initial_robot_qpos"].copy()
        arm = data["arm_joint_indices"]
        goal = data["right_task_pad"][0]
        gates = np.asarray(meta["torso_pitch_limit_deg"])
        lift = data["object_clearance_mm"]
        contact = data["bilateral_substeps"]
        times = data["source_frames"]
        picks = np.flatnonzero(data["live_carry_anchor_rows"] & ~np.r_[False,data["live_carry_anchor_rows"][:-1]])
        grab = [{"carry_start": int(times[i]), "previous_clearance_mm": float(lift[i-1]),
                 "previous_bilateral_substeps": int(contact[i-1]),
                 "previous_physics_substeps": int(data["physics_substeps"][i-1])} for i in picks]
    with np.load(package/"paired_targets.npz") as pair:
        route = pair["base_reference_se2"]
        route_m = float(np.linalg.norm(np.diff(route[:,:2],axis=0),axis=1).sum())
    scene, robot = r1._build_scene(planar_base=True)
    robot.set_root_pose(r1.sapien.Pose())
    joints = robot.get_active_joints()
    limits = np.array([joints[i].get_limits()[0] for i in arm])
    collision_margin = body_support_clearance(robot, supports, float(meta.get("support_height_m",.045)))
    seed_q = seed.copy()
    target_arm = seed_q[arm].copy()
    variable_ids = np.r_[np.arange(3),arm]
    variables = seed[variable_ids].copy()
    envelope = np.zeros((3,len(variable_ids)))
    envelope[:,9:12] = np.tril(np.ones((3,3)))*[1.,1.,-1.]
    angles = np.deg2rad(gates)
    lin = LinearConstraint(envelope,-angles,angles)

    def fk(x):
        q = seed.copy()
        q[variable_ids] = x
        robot.set_qpos(q)
        pos, rot = r1.bp._gripper_pad_fk(robot,"right",arm,q[arm])
        return pos, rot, collision_margin().min()

    def record(x):
        p, R, clearance = fk(x)
        return dict(base_world_se2=x[:3].tolist(), q_rad=x[3:].tolist(),
                    joint_names=[joints[j].get_name() for j in arm],
                    pad_mm=float(1000*np.linalg.norm(p-goal[:3,3])),
                    pad_deg=float(np.rad2deg(Rotation.from_matrix(R.T@goal[:3,:3]).magnitude())),
                    torso_deg=np.rad2deg(envelope@x).tolist(), base_body_clearance_mm=1000*float(clearance),
                    min_joint_margin_deg=float(np.rad2deg(np.min(
                        np.minimum(x[3:]-limits[:,0],limits[:,1]-x[3:])))))

    def residual(x):
        p, R, clearance = fk(x)
        orientation = Rotation.from_matrix(R.T@goal[:3,:3]).as_rotvec()
        return (np.linalg.norm(p-goal[:3,3])**2 + .045**2*(orientation@orientation)
                + .04*np.linalg.norm(x[:2]-variables[:2])**2
                + .005*(x[2]-variables[2])**2
                + .00015*np.linalg.norm(x[3:]-target_arm)**2
                + max(0.,-float(clearance))**2)

    original = record(variables)
    robot.set_qpos(seed)
    hull = np.concatenate([
        shape_vertices(shape) @ link.get_entity_pose().to_transformation_matrix()[:3,:3].T
        + np.asarray(link.get_entity_pose().p)
        for link in robot.get_links()
        if link.get_name() == "base_link" or link.get_name().startswith(("wheel_motor_link", "steer_motor_link"))
        for shape in link.get_collision_shapes()])
    widths = np.ptp(hull,axis=0)
    out = {}
    # Keep the registered allowance separate from the existing 50 mm seam
    # budget. The second search is an offline planning diagnostic.
    for key, radius in (("registered",meta["base_reference_xy_tolerance_m"]),("within_50mm",.05)):
        yaw = np.deg2rad(meta["base_reference_yaw_tolerance_deg"] if key == "registered" else 3.)
        band = np.array([radius,radius,yaw])
        bounds = Bounds(np.r_[variables[:3]-band,limits[:,0]],np.r_[variables[:3]+band,limits[:,1]])
        constraint = {"type":"ineq","fun":lambda x: radius**2-np.linalg.norm(x[:2]-variables[:2])**2}
        candidates = []
        for warm in (variables, np.r_[variables[:9],np.zeros(4)]):
            fit = minimize(residual,warm,method="SLSQP",bounds=bounds,constraints=[lin,constraint],
                           options=dict(maxiter=150,ftol=1e-9,eps=2e-4))
            item = record(fit.x)
            item.update(solver_success=bool(fit.success), message=str(fit.message),
                        base_shift_mm=1000*float(np.linalg.norm(fit.x[:2]-variables[:2])))
            candidates.append(item)
        out[key] = candidates

    candidate = min(
        (x for x in out["within_50mm"] if x["solver_success"] and x["base_body_clearance_mm"] >= 0),
        key=lambda x: x["pad_mm"], default=None)
    if candidate is not None:
        q = seed.copy()
        q[variable_ids] = [*candidate["base_world_se2"], *candidate["q_rad"]]
        robot.set_qpos(q)
        robot.set_qvel(np.zeros_like(q))
        material = scene.create_physical_material(1.,.9,0.)
        r1.add_supports(scene,supports,material,float(meta.get("support_height_m",.045)))
        with np.load(trace) as data:
            pose = data["initial_object_pose"]
            first = {k:data[f"issued_drive_{k}"][0] for k in ("stiffness","damping","force_limit")}
        name,spec = next(iter(meta["objects"].items()))
        r1.add_object(scene,package,name,spec,pose,material)
        for i,j in enumerate(joints):
            properties = {k:float(v[i]) for k,v in first.items() if np.isfinite(v[i])}
            j.set_drive_property(**properties)
            j.set_drive_target(float(q[i]))
            j.set_drive_velocity_target(0.)
        links = {link.get_name() for link in robot.get_links()}
        readback, collisions = [], 0
        for _ in range(round(1/scene.get_timestep())):
            r1.rg.step_sim(scene,robot)
            readback.append(robot.get_qpos()[variable_ids])
            for contact in scene.get_contacts():
                a,b = [v.get_entity().get_name() for v in contact.bodies]
                if ((a in links and b in supports) or (b in links and a in supports)) and any(
                    np.linalg.norm(pt.impulse)>1e-6 for pt in contact.points):
                    collisions += 1
        trace_q = np.asarray(readback)
        worst = np.rad2deg(np.max(np.abs(trace_q@envelope.T),axis=0))
        candidate["static_readback"] = dict(
            samples=len(trace_q), worst_abs_torso_deg=worst.tolist(),
            within_original_pitch=bool(np.all(worst<=gates)),
            support_contact_events=collisions,
            position_drift_mm=1000*float(np.linalg.norm(np.ptp(trace_q[:,:2],axis=0))),
            final=record(trace_q[-1]))
    collided = {name: (trimesh.load(spec["collision_mesh"],force="mesh",process=False).bounds*1000).tolist()
                for name,spec in supports.items()}
    obj_name, obj_spec = next(iter(meta["objects"].items()))
    bottle = trimesh.load(package/obj_spec["collision_mesh"],force="mesh",process=False)
    report = dict(scale_anchors="No independent measured bottle or furniture dimension in frozen package",
        registration=meta["source_registration"], r1_chassis_bbox_mm=(widths*1000).tolist(),
        support_collision_bounds_mm=collided, support_centers_mm={
            name:(1000*np.asarray(support["center"])).tolist() for name,support in supports.items()},
        bottle_collider_xyz_mm=(bottle.extents*1000).tolist(), route_length_m=route_m,
        uniform_115_geometry_only=dict(bottle_collider_xyz_mm=(bottle.extents*1150).tolist(),
            support_center_height_mm={name:1150*support["center"][2] for name,support in supports.items()},
            route_length_m=route_m*1.15),
        physical_pickups=grab, original_start=original, joint_station_start_candidates=out)
    output.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package","trace","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    screen(args.package,args.trace,args.output)
