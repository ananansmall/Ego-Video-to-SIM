"""Branch the frozen issued-drive replay at its measured station arrival."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.agent6.test.checks.replay_issued_drive import replay, r1
from release_clearance import shape_vertices
from render_multicontact import underlay_coplanar_ground_visual
from r1_head_view import HEAD_FOV_Y, HEAD_HEIGHT, HEAD_WIDTH


def measure(scene, obj, support, fingers, links):
    load, finger_load, hits = 0., dict.fromkeys(fingers, 0.), False
    other_object_contact = False
    for c in scene.get_contacts():
        a, b = [v.get_entity().get_name() for v in c.bodies]
        impulse = sum(float(np.linalg.norm(p.impulse)) for p in c.points)
        if impulse <= 1e-6:
            continue
        hits |= (a == support and b in links) or (b == support and a in links)
        if obj not in (a, b):
            continue
        other = b if a == obj else a
        if other == support:
            load += (1 if a == obj else -1) * sum(float(p.impulse[2]) for p in c.points)
        elif other in finger_load:
            finger_load[other] += impulse
        else:
            other_object_contact = True
    return load, list(finger_load.values()), hits, other_object_contact


def probe(package, source, verdict, config, out, *, transfer_on_load):
    arrival = verdict["other_arrival_grasps"][-1]
    with np.load(source) as data, np.load(package/"paired_targets.npz") as pair:
        row = arrival["lowering_control_row"]
        prefix = int(data["physics_substeps"][:row].sum())
        expected_q = data["issued_drive_measured_qpos"][prefix-1]
        expected_pose = data["issued_drive_measured_object_pose"][prefix-1]
        expected_v = data["issued_drive_measured_object_linear_velocity_m_s"][prefix-1]
        expected_w = data["issued_drive_measured_object_angular_velocity_rad_s"][prefix-1]
        obj = str(pair["object_ids"][0])
        support = arrival["support_id"]
        release_rows = np.flatnonzero(pair["support_ids"] == support)
        goal = pair["T_world_object"][release_rows[-1]].copy()
        fps = float(data["playback_fps"])
        seam = int(pair["src_frames"][row-1])

    def run(scene, robot, body, dynamic, supports, geom, trace, output):
        import imageio.v2 as imageio
        joints = robot.get_active_joints()
        names = trace["issued_drive_joint_names"].tolist()
        arm = [names.index(f"right_arm_joint{i}") for i in range(1, 7)] + [
            names.index(f"torso_joint{i}") for i in range(1, 5)]
        fingers = ["right_gripper_finger_link1", "right_gripper_finger_link2"]
        jaw = [names.index(f"right_gripper_finger_joint{i}") for i in (1, 2)]
        link = robot.find_link_by_name("right_gripper_link")
        links = {j.get_name() for j in robot.get_links()}
        dt = float(scene.get_timestep())
        limits = np.array([joints[i].get_limits()[0] for i in arm])
        command = trace["issued_drive_targets"][prefix-1].copy()
        for joint in joints:
            joint.set_drive_velocity_target(0.)
        np.testing.assert_array_equal(robot.get_qpos(), expected_q)
        np.testing.assert_array_equal(body.get_pose().to_transformation_matrix(), expected_pose)
        np.testing.assert_array_equal(dynamic.get_linear_velocity(), expected_v)
        np.testing.assert_array_equal(dynamic.get_angular_velocity(), expected_w)
        vertices = np.concatenate([shape_vertices(s) for s in dynamic.get_collision_shapes()])
        radius = np.linalg.norm(vertices, axis=1).max()
        weight = geom["objects"][obj]["mass_kg"]*9.81
        min_load = weight*geom["release_support_fraction"]
        rest = config["verification"].get("rest_position_span_mm", 5.)/1000
        speed_limit = rest/.25
        tilt_limit = np.arctan2(rest, np.ptp(vertices[:, 2]))
        required = int(np.ceil(3 / fps / dt))
        one_second = round(1 / dt)
        stride = round(1 / fps / dt)
        seed_scene, scratch = r1._build_scene(planar_base=True)
        scratch.set_root_pose(r1.sapien.Pose())
        scratch.set_qpos(expected_q)

        def pad_pose():
            T = link.get_entity_pose().to_transformation_matrix()
            T[:3,3] += r1.rg.PAD_FWD*T[:3,0]
            return T

        # Hold the measured object-to-pad transform and XY during the descent.
        pad = pad_pose()
        anchor = np.linalg.solve(expected_pose, pad)
        upright = goal.copy()
        upright[:2,3] = expected_pose[:2,3]
        footprint = vertices @ upright[:3,:3].T + upright[:3,3]
        top, inside = r1._support_seat_surface(footprint, supports[support])
        if not inside:
            upright[:2,3] = goal[:2,3]
            footprint = vertices @ upright[:3,:3].T + upright[:3,3]
            top, inside = r1._support_seat_surface(footprint, supports[support])
        if not inside:
            raise ValueError("Measured arrival and authored destination miss the seat")
        upright[2,3] = top - (vertices @ upright[2,:3]).min()
        landing_pad = upright @ anchor
        if "scene_visual" in geom:
            scene_visual = r1.asset(package, geom["scene_visual"])
            builder = scene.create_actor_builder()
            builder.add_visual_from_file(str(scene_visual))
            builder.build_static(name="source_scene_visual")
            underlay_coplanar_ground_visual(scene, scene_visual)
        view = scene.add_camera("third", 480, 360, np.deg2rad(51), .025, 30.)
        camera_center = np.r_[upright[:2,3], top+.32]
        view.entity.set_pose(r1.rg.look_at_pose(camera_center+[-1.5,-1.45,.88], camera_center))
        head = scene.add_mounted_camera("head", robot.find_link_by_name("zed_link").entity,
            r1.sapien.Pose([0,0,0],[.5,.5,-.5,.5]), HEAD_WIDTH, HEAD_HEIGHT, HEAD_FOV_Y, .001, 30.)
        head.set_fovx(np.deg2rad(100.83704311108994))
        head.set_fovy(HEAD_FOV_Y)
        cams = (head, view)
        ns = min(8, stride)
        stable = supported = 0
        opened_at = unloaded_at = withdrawal_at = None
        finger_force = 28.
        jaw0 = expected_q[jaw].copy()
        closed_cmd = command[jaw].copy()
        jaw_max = min(float(joints[j].get_limits()[0][1]) for j in jaw)
        opening = closed_cmd.copy()
        target = pad.copy()
        rows, positions, robot_state, object_state, issued = [], [], [], [], []
        slot_load = []
        release_pad = None
        retreat_axis = None
        transfer_ticks = 0
        # For the first second, approach continuously. Use load feedback once
        # the bottom is close. Each simulation tick keeps the physical state.
        with imageio.get_writer(output/"head.mp4", fps=fps, macro_block_size=1) as first,              imageio.get_writer(output/"third.mp4", fps=fps, macro_block_size=1) as third:
            # Reserve the time needed to reach the original envelope at this
            # retreat speed, plus a full observation second after arrival.
            retreat_budget = int(np.ceil((2*r1.rg.PAD_FWD + radius)/speed_limit/dt))
            for tick in range(9*one_second + retreat_budget):
                if tick % ns == 0:
                    actual = pad_pose()
                    if opened_at is None:
                        linear = landing_pad[:3,3] - target[:3,3]
                        feed = speed_limit*ns*dt
                        if tick < one_second or not slot_load:
                            target[:3,3] += linear*min(1., feed/max(1e-12,np.linalg.norm(linear)))
                        else:
                            target[:2,3] += linear[:2]*min(1., feed/max(1e-12,np.linalg.norm(linear[:2])))
                            mean_force = float(np.mean(slot_load))/dt
                            correction = np.clip(1-mean_force/weight, -1., 1.)
                            if target[2,3] > landing_pad[2,3]+rest:
                                correction = 1.
                            target[2,3] = np.clip(target[2,3]-feed*correction,
                                                    landing_pad[2,3]-rest, pad[2,3]+rest)
                        rot = Rotation.from_matrix(target[:3,:3].T @ landing_pad[:3,:3]).as_rotvec()
                        target[:3,:3] = target[:3,:3] @ Rotation.from_rotvec(
                            rot*min(1., speed_limit*ns*dt/max(radius*np.linalg.norm(rot),1e-12))).as_matrix()
                        if unloaded_at is not None and stable >= required:
                            # While unloading, hold the supported wrist target.
                            if release_pad is None:
                                release_pad = target.copy()
                            target = release_pad.copy()
                    elif max(opening) >= jaw_max-1e-6:
                        # The wrist moves only once the driver has opened the jaws.
                        pos = body.get_pose().to_transformation_matrix()[:3,3]
                        if np.linalg.norm(actual[:3,3]-pos)-radius < 2*r1.rg.PAD_FWD:
                            dist = speed_limit*ns*dt
                            if retreat_axis is None:
                                # Use one continuous escape ray away from the
                                # released hull. Score the actual collision
                                # and held-object state after each substep.
                                retreat_axis = actual[:3,3] - pos
                                retreat_axis[2] = max(retreat_axis[2], 0.)
                                retreat_axis /= np.linalg.norm(retreat_axis)
                            target[:3,3] += dist*retreat_axis
                    slot_load.clear()
                    scratch.set_qpos(robot.get_qpos())
                    cmd = r1.bp.limit_aware_resolve(scratch, "right", arm, command[arm],
                        limits[:,0], limits[:,1], w_pos=42., w_ori=10.,
                        target=(target[:3,3], target[:3,:3]))
                    command[arm] = cmd
                    for i in arm:
                        joints[i].set_drive_target(float(command[i]))
                if unloaded_at is not None:
                    supports_weight = (not transfer_on_load or tick >= required
                        and sum(v[2] for v in rows[-required:])/required >= min_load)
                    transfer_ticks = min(one_second, transfer_ticks+1) if supports_weight else max(0, transfer_ticks-1)
                    progress = transfer_ticks/one_second
                    finger_force = 28.**(1.-progress)*weight**progress
                    for i in jaw:
                        joints[i].set_drive_property(stiffness=4000., damping=120., force_limit=finger_force)
                if opened_at is not None:
                    opening = np.minimum(jaw_max, opening + (jaw_max-closed_cmd)/one_second)
                    command[jaw] = opening
                    for i in jaw:
                        joints[i].set_drive_target(float(command[i]))
                r1.rg.step_sim(scene, robot)
                load, finger_load, hit, other = measure(scene, obj, support, fingers, links)
                slot_load.append(load)
                pose = body.get_pose().to_transformation_matrix()
                pos = pose[:3,3]
                tilt = np.arccos(np.clip(pose[2,:3]@upright[2,:3],-1.,1.))
                lin = np.linalg.norm(dynamic.get_linear_velocity())
                ang = np.linalg.norm(dynamic.get_angular_velocity())
                loaded = load/dt >= min_load and not hit and not other
                quiet = loaded and lin+radius*ang <= speed_limit and tilt <= tilt_limit
                stable = stable+1 if quiet else 0
                if opened_at is None and unloaded_at is None:
                    start_transfer = stable >= required
                    if transfer_on_load and tick >= required and tilt <= tilt_limit:
                        recent = rows[-required:]
                        start_transfer |= all(not v[13] and not v[14] for v in recent) and all(
                            np.mean([v[2] for v in group]) >= min_load
                            for group in np.array_split(recent, 3))
                    if start_transfer:
                        unloaded_at = tick
                if opened_at is None and unloaded_at is not None and transfer_ticks >= one_second and stable >= required:
                    opened_at = tick
                actual_open = bool(np.all(robot.get_qpos()[jaw] > jaw0+0.001))
                gap = np.linalg.norm(pad_pose()[:3,3]-pos)-radius
                clear = bool(opened_at is not None and loaded and actual_open and not any(finger_load)
                             and gap >= 2*r1.rg.PAD_FWD)
                if clear and withdrawal_at is None:
                    withdrawal_at = tick
                supported = supported+1 if clear else 0
                positions.append(pos.copy())
                rows.append([tick, (tick+1)*dt, load/dt, *np.array(finger_load)/dt, lin, ang,
                             np.degrees(tilt), finger_force, stable, opened_at is not None, actual_open,
                             gap, hit, other, supported])
                robot_state.append(robot.get_qpos().copy())
                object_state.append(pose.copy())
                issued.append(command.copy())
                if tick % stride == 0:
                    scene.update_render()
                    for cam, writer in zip(cams,(first,third)):
                        cam.take_picture()
                        writer.append_data(np.uint8(255*np.clip(cam.get_picture("Color")[:,:,:3],0,1)))
                if opened_at is not None and hit:
                    break
                if supported >= one_second and np.linalg.norm(np.ptp(positions[-one_second:], axis=0)) <= rest:
                    break
        fields = ("step","time_s","vertical_support_n","left_pad_n","right_pad_n",
                  "bottle_speed_m_s","bottle_angular_rad_s","bottle_tilt_deg","finger_force_limit_n",
                  "stable_substeps","open_command","measured_open","retreat_gap_m","support_hit",
                  "other_object_contact","independent_substeps")
        with (output/"substeps.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows(rows)
        with h5py.File(output/"seat-probe.hdf5","w") as h:
            h.attrs.update(dt_s=dt, arrival_source_frame=seam, pair_sha256=str(trace["loaded_pair_sha256"]),
                           source_trace_sha256=r1.hashlib.sha256(source.read_bytes()).hexdigest(),
                           support_id=support)
            h["joint_names"] = np.asarray(names, dtype=h5py.string_dtype())
            h["state/robot_qpos"] = robot_state
            h["state/T_world_object"] = object_state
            h["action/drive_targets"] = issued
            for j, key in enumerate(fields):
                h[f"events/{key}"] = np.asarray([line[j] for line in rows])
        result = dict(exact_replayed_prefix_steps=prefix, arrival_source_frame=seam,
                      support_id=support, seat_collision_z_m=top, load_threshold_n=min_load,
                      stable_threshold_substeps=required, peak_support_n=max(v[2] for v in rows),
                      max_stable_substeps=max(v[9] for v in rows), unloading_step=unloaded_at,
                      open_request_step=opened_at,
                      measured_open_step=next((v[0] for v in rows if v[10] and v[11]), None),
                      withdrawal_step=withdrawal_at, peak_independent_substeps=max(v[-1] for v in rows),
                      support_collision_substeps=sum(v[13] for v in rows),
                      settled=bool(supported >= one_second and
                                   np.linalg.norm(np.ptp(positions[-one_second:],axis=0)) <= rest))
        (output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
        return result

    return replay(package, source, out, branch=(prefix, run))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "source", "verdict", "config", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--transfer-on-load", action="store_true")
    args = parser.parse_args()
    print(json.dumps(probe(args.package, args.source, json.loads(args.verdict.read_text()),
                           json.loads(args.config.read_text()), args.output,
                           transfer_on_load=args.transfer_on_load), indent=2))
