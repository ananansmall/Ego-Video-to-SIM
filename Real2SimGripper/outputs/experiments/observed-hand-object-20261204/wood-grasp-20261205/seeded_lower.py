"""Isolate a fixed-station lowering with a measured grasp and physical release gate."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from pipeline.agent3.stage2 import replay_multicontact as r1
from pipeline.validate_mobile_suite import digest


def bottom_normal(vertices, down):
    """Area-weight the dominant underside plane of the actual PhysX hull."""
    hull = ConvexHull(vertices)
    normals = hull.equations[:, :3]
    eligible = (normals @ down) > .8
    normals = normals[eligible]
    if not len(normals):
        raise ValueError("PhysX hull has no supporting face near the authored underside")
    triangles = vertices[hull.simplices[eligible]]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                  triangles[:, 2] - triangles[:, 0]), axis=1)
    _, labels = np.unique(normals.round(3), axis=0, return_inverse=True)
    face = labels == np.bincount(labels, weights=area).argmax()
    normal = np.average(normals[face], axis=0, weights=area[face])
    return normal / np.linalg.norm(normal)


def run(package, capture, config, receipt, out, supported_unload=False,
        collider_bottom_normal=False):
    g = json.loads((package / "geometry.json").read_text())
    p = json.loads(receipt.read_text())
    gate = json.loads(config.read_text())
    hashes = {"pair_sha256": package / "paired_targets.npz", "trace_sha256": capture,
              "geometry_sha256": package / "geometry.json", "config_sha256": config,
              "urdf_sha256": Path(r1.bp.R1_URDF)}
    if any(digest(path) != p[key] for key, path in hashes.items()):
        raise ValueError("Lowering receipt differs from the frozen capture")
    w = p["selected"]
    if not w or w["station"] != "frozen_route":
        raise ValueError("Missing eligible frozen station")
    obj, support = p["object_id"], p["support_id"]
    with np.load(capture, allow_pickle=False) as t, np.load(hashes["pair_sha256"], allow_pickle=False) as pair:
        frames = t["source_frames"]
        cue, = np.flatnonzero((frames == p["opening_source_frame"]) & (t["support_ids"] == support))
        lower = np.flatnonzero(t["carry_lower_started_rows"][:cue + 1])[0]
        source_row, = np.flatnonzero(pair["src_frames"] == frames[cue])
        width = float(p.get("closed_width_m", t["executed_grip"][cue].max()))
        open_width = float(pair["grip"][source_row].max())
        travel = int(t["physics_substeps"][lower:cue].sum())
        one_control_row = int(t["physics_substeps"][cue])
    out.mkdir()
    scene, robot = r1._build_scene()
    dt = float(scene.get_timestep())
    yaw = Rotation.from_quat(np.asarray(r1.rg.R1_BASE_Q)[[1, 2, 3, 0]]).as_euler("xyz")[2]
    robot.set_root_pose(r1.bp.se2_pose(*(np.asarray(w["world_se2"]) - np.r_[r1.rg.R1_BASE_P[:2], yaw])))
    mat = scene.create_physical_material(1., .9, 0.)
    supports = r1.resolved_supports(package, g["supports"])
    # The authored support collision mesh can also be drawn in this diagnostic.
    supports[support]["visual_mesh"] = supports[support]["collision_mesh"]
    r1.add_supports(scene, supports, mat, g.get("support_height_m", .045))
    high = np.asarray(p["lower_world_pad"][0]) @ np.linalg.inv(p["object_to_pad"])
    object_body = r1.add_object(scene, package, obj, g["objects"][obj], high, mat)
    dynamic = next(c for c in object_body.get_components() if hasattr(c, "get_linear_velocity"))
    from release_clearance import shape_vertices
    hull = np.concatenate([shape_vertices(s) for s in dynamic.get_collision_shapes()])
    object_radius = np.linalg.norm(hull, axis=1).max()
    mass = g["objects"][obj]["mass_kg"]
    verify = gate.get("verification", {})
    span = verify.get("rest_position_span_mm", 5.) / 1000
    tilt_limit = np.arctan2(span, np.ptp(hull[:, 2]))
    required = g.get("release_support_fraction", .5) * mass * 9.81 * dt
    hold = gate.get("transport", {}).get("hold_confirmation_substeps", 12)
    # Mirror the released support window: three loaded control rows, in addition to stable substeps.
    dwell = max(hold, 3 * one_control_row)
    wrist = robot.find_link_by_name("right_gripper_link")
    names = [j.get_name() for j in robot.get_active_joints()]
    order = [p["joint_names"].index(n) for n in names]
    q_path = np.array([sample["q_rad"] for sample in w["waypoints"]])[:, order]
    fingers = [names.index(f"right_gripper_finger_joint{i}") for i in (1, 2)]
    contacts = [f"right_gripper_finger_link{i}" for i in (1, 2)]
    robot_names = {link.get_name() for link in robot.get_links()}
    joints = robot.get_active_joints()
    torso = [names.index(f"torso_joint{i}") for i in (1, 2, 3)]
    active = [names.index(n) for n in names if n.startswith(("right_arm_joint","torso_joint"))]
    limits = np.array([joints[i].get_limits()[0] for i in active])
    robot.set_qpos(q_path[0])
    for i, joint in enumerate(joints):
        props = (4000., 120., 28.) if i in fingers else (2400., 150., np.inf)
        joint.set_drive_property(stiffness=props[0], damping=props[1], force_limit=props[2])
        joint.set_drive_target(float(q_path[0,i]))
    plan = np.asarray(p["world_T_object_seat"])
    world_up = np.array([0., 0., 1.])
    local_down = bottom_normal(hull, -plan[:3, :3].T @ world_up) if collider_bottom_normal else None
    camera = scene.add_camera("seat", 544, 344, .85, .02, 10)
    point = plan[:3, 3]
    camera.entity.set_pose(r1.rg.look_at_pose(point+[.42,.39,.27], point+[0,0,.09]))
    rows, frames, qa, issued, object_states = [], [], [], [], []
    loaded = rest = 0
    first_rest = None
    release = measured_open = None
    load_history = deque(maxlen=3*one_control_row)
    transfer_steps = 0
    rest_positions = []
    before = jaw = None
    steps = travel + round((verify.get("terminal_seat_budget_s", 3.) + 1.) / dt)
    for i in range(steps):
        phase = np.clip((i+1) / travel, 0, 1)
        q = np.array([np.interp(phase, np.linspace(0,1,len(q_path)), q_path[:,k]) for k in range(len(names))])
        if release is None:
            q[fingers] = width
        else:
            jaw = np.minimum(open_width, jaw + dt*(open_width-width))
            q[fingers] = jaw
        bars = np.asarray(load_history)
        loaded_rows = (len(bars) == load_history.maxlen
                       and (bars.reshape(3, one_control_row).mean(axis=1) >= required).all())
        if supported_unload and i >= travel and loaded_rows:
            transfer_steps = min(transfer_steps+1, round(1/dt))
        elif release is None:
            transfer_steps = max(0, transfer_steps-1)
        ratio = transfer_steps*dt
        force_limit = 28.**(1.-ratio)*(mass*9.81)**ratio
        for j in fingers:
            joints[j].set_drive_property(stiffness=4000., damping=120., force_limit=force_limit)
        for joint, value in zip(joints, q):
            joint.set_drive_target(float(value))
        r1.rg.step_sim(scene, robot)
        actual = robot.get_qpos()
        pose = object_body.get_pose().to_transformation_matrix()
        speed = np.linalg.norm(dynamic.get_linear_velocity()) + object_radius*np.linalg.norm(dynamic.get_angular_velocity())
        bottle_up = -pose[:3, :3] @ local_down if collider_bottom_normal else pose[:3, 2]
        slope = np.arccos(np.clip(bottle_up @ (world_up if collider_bottom_normal else plan[:3, 2]), -1., 1.))
        load = palm = 0.
        seat_up = np.zeros(3)
        seat_point = np.zeros(3)
        jaw_load = dict.fromkeys(contacts, 0.)
        collision = other_object_contact = False
        for c in scene.get_contacts():
            a,b = [x.get_entity().get_name() for x in c.bodies]
            impulse = sum(float(np.linalg.norm(x.impulse)) for x in c.points)
            if impulse <= 1e-6:
                continue
            if obj in (a,b):
                other = b if a==obj else a
                if other == support:
                    for pt in c.points:
                        normal = np.asarray(pt.normal, float)
                        if abs(normal[2]) > .8:
                            vertical_impulse = abs(float(pt.impulse[2]))
                            load += vertical_impulse
                            seat_up += np.copysign(vertical_impulse, normal[2]) * normal
                            seat_point += vertical_impulse * np.asarray(pt.position, float)
                elif other == "right_gripper_link":
                    palm += impulse
                elif other in jaw_load:
                    jaw_load[other] += impulse
                else:
                    other_object_contact = True
            elif ((a in robot_names and b in supports) or (b in robot_names and a in supports)
                  or (a in robot_names and b in robot_names and set((a,b)) != set(contacts))):
                collision = True
        load_history.append(load if not collision and palm <= 1e-6 and not other_object_contact else 0.)
        guard = (load >= required and speed*.25 <= span and slope <= tilt_limit
                 and not collision and palm <= 1e-6 and not other_object_contact)
        loaded = loaded + 1 if i>=travel and guard else 0
        if release is None and loaded >= dwell and all(v>0 for v in jaw_load.values()):
            release = i
            before = actual[fingers].copy()
            jaw = before.copy()
        if release is not None and measured_open is None and r1.measured_jaw_opening(actual[fingers],before,open_width):
            measured_open = i
        if measured_open is not None and guard and not any(jaw_load.values()):
            rest_positions.append(pose[:3,3].copy())
            if len(rest_positions)>round(1/dt):
                rest_positions.pop(0)
            rest = len(rest_positions)
            if rest==round(1/dt) and np.linalg.norm(np.ptp(rest_positions,axis=0))<=span and first_rest is None:
                first_rest = i+1-rest
        else:
            rest_positions.clear()
            rest = 0
        gap, inside = r1._support_seat_surface(hull @ pose[:3,:3].T + pose[:3,3],supports[support])
        bottom = float(np.min(hull @ pose[2,:3]) + pose[2,3])
        actual_pitch = np.degrees(np.cumsum(actual[torso]*[1.,1.,-1.]))
        margin = float(np.degrees(np.min(np.minimum(actual[active]-limits[:,0],limits[:,1]-actual[active]))))
        rows.append(dict(step=i,time_s=(i+1)*dt,bottom_gap_mm=1000*(bottom-gap) if inside else np.nan,
                         tilt_deg=np.degrees(slope),speed_m_s=speed,support_ns=load,palm_ns=palm,
                         finger1_ns=jaw_load[contacts[0]],finger2_ns=jaw_load[contacts[1]],collision=collision,
                         stable_substeps=loaded,force_limit_n=force_limit,authorized=release is not None,actual_open=measured_open is not None,
                         independent_substeps=rest,joint_margin_deg=margin,
                         torso1_deg=actual_pitch[0],torso2_deg=actual_pitch[1],torso3_deg=actual_pitch[2]))
        if collider_bottom_normal:
            seat_norm = np.linalg.norm(seat_up)
            contact_up = seat_up / seat_norm if seat_norm else np.full(3, np.nan)
            contact_m = seat_point / load if load else np.full(3, np.nan)
            rows[-1].update(bottle_up_x=bottle_up[0], bottle_up_y=bottle_up[1], bottle_up_z=bottle_up[2],
                            seat_up_x=contact_up[0], seat_up_y=contact_up[1], seat_up_z=contact_up[2],
                            seat_contact_x_m=contact_m[0], seat_contact_y_m=contact_m[1], seat_contact_z_m=contact_m[2],
                            bottom_to_seat_deg=float(np.degrees(np.arccos(np.clip(
                               bottle_up @ contact_up, -1., 1.)))))
        qa.append(actual.copy())
        issued.append(q.copy())
        object_states.append(pose)
        if i%max(1,round(.125/dt))==0 or i in (release,measured_open):
            scene.update_render(); camera.take_picture()
            frame = Image.fromarray((255*np.clip(camera.get_picture("Color")[:,:,:3],0,1)).astype(np.uint8))
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0,0,544,28),fill="#18212e")
            draw.text((6,4), f"{(i+1)*dt:.2f}s | wood {load/dt:.2f}N | palm {palm/dt:.1f}N | auth {int(release is not None)} | open {int(measured_open is not None)}",fill="white")
            frames.append(frame)
        if first_rest is not None:
            break
    with (out/"lower.csv").open("w",newline="") as s:
        writer=csv.DictWriter(s,rows[0],lineterminator="\n");writer.writeheader();writer.writerows(rows)
    with h5py.File(out/"lower.hdf5","w") as s:
        s.attrs.update(profile="fixed-station diagnostic",pair_sha256=p["pair_sha256"],time_step_s=dt,
                       terminology="joint radians and per-finger prismatic metres; world object poses",
                       world_se2=w["world_se2"])
        s.create_dataset("state/q_actual",data=qa);s.create_dataset("action/q_target",data=issued)
        s.create_dataset("object/T_world_object",data=object_states)
        s.create_dataset("joint_names",data=np.asarray(names,dtype="S"))
        for key in rows[0]:
            s.create_dataset("trace/"+key,data=[row[key] for row in rows])
    frames[0].save(out/"lower.gif",save_all=True,append_images=frames[1:],duration=160,optimize=True,loop=0)
    margin=min(x["joint_margin_deg"] for x in rows)
    pitch=np.max(np.abs([[x[f"torso{k}_deg"] for k in (1,2,3)] for x in rows]),axis=0)
    report=dict(supported_unload=supported_unload,minimum_finger_force_limit_n=min(x["force_limit_n"] for x in rows),rows=len(rows),travel_substeps=travel,held_stable_substeps_max=max(x["stable_substeps"] for x in rows),
                required_stable_substeps=dwell,authorization_step=release,measured_open_step=measured_open,
                rest_start_step=first_rest,palm_contact_rows=sum(x["palm_ns"]>0 for x in rows),
                peak_support_force_n=max(x["support_ns"] for x in rows)/dt,collision_rows=sum(x["collision"] for x in rows),
                min_joint_margin_deg=margin,max_pitch_deg=pitch.tolist(),limits=list(p["torso_limits_deg"]),
                success=bool(first_rest is not None and margin>=0 and np.all(pitch<=p["torso_limits_deg"])
                             and not any(x["collision"] for x in rows)))
    if collider_bottom_normal:
        report.update(bottom_normal_source="actual PhysX hull facets",
                      bottom_normal_in_object=local_down.tolist(), final_tilt_deg=rows[-1]["tilt_deg"],
                      final_bottom_to_seat_deg=rows[-1]["bottom_to_seat_deg"]
                      if np.isfinite(rows[-1]["bottom_to_seat_deg"]) else None,
                      final_seat_normal_world=[rows[-1][f"seat_up_{axis}"] for axis in "xyz"]
                      if np.isfinite(rows[-1]["seat_up_z"]) else None,
                      final_seat_contact_world_m=[rows[-1][f"seat_contact_{axis}_m"] for axis in "xyz"]
                      if np.isfinite(rows[-1]["seat_contact_z_m"]) else None)
    (out/"lower.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("package","capture","config","receipt","output"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--supported-unload",action="store_true")
    ap.add_argument("--collider-bottom-normal",action="store_true")
    arg=ap.parse_args()
    run(arg.package,arg.capture,arg.config,arg.receipt,arg.output,arg.supported_unload,arg.collider_bottom_normal)
