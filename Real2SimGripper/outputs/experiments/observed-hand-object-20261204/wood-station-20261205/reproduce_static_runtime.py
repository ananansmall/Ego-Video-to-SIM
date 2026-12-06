#!/usr/bin/env python3
"""Runtime-gain R1/wood-chair/bottle trace at the frozen final lowering waypoint."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "pipeline/shared"), str(ROOT / "pipeline/agent3/stage0"),
                str(ROOT / "pipeline/agent3/stage2")]
from cb_large_range_sim import _build_scene, bp, rg
from replay_multicontact import add_object, add_supports, resolved_supports

receipt_path = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir()
PACKAGE = ROOT / "inputs/frozen/chairbottle/package"
geometry_path = PACKAGE / "geometry.json"
receipt = json.loads(receipt_path.read_text())
geometry = json.loads(geometry_path.read_text())
selected = receipt["selected"]
waypoint = selected["waypoints"][-1]
target_pad = np.asarray(receipt["lower_world_pad"][-1], dtype=float)
seat_pose = np.asarray(receipt["world_T_object_seat"], dtype=float)
object_to_pad = np.asarray(receipt["object_to_pad"], dtype=float)
object_pose_from_pad = target_pad @ np.linalg.inv(object_to_pad)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

hashes = {
    "geometry": (sha(geometry_path), receipt["geometry_sha256"]),
    "urdf": (sha(bp.R1_URDF), receipt["urdf_sha256"]),
    "case_collision.obj": (sha(PACKAGE / "case_collision.obj"), geometry["asset_sha256"]["case_collision.obj"]),
    "wood_collision_mesh": (sha(PACKAGE / geometry["supports"]["wooden_chair"]["collision_mesh"]),
                            geometry["asset_sha256"]["scene_assets/table.obj"]),
}
if any(actual != expected for actual, expected in hashes.values()):
    raise ValueError(f"Frozen input hash mismatch: {hashes}")
if not np.allclose(object_pose_from_pad, seat_pose, rtol=0., atol=1e-10):
    raise ValueError("Last pad/object grasp transform does not reproduce the frozen seat pose")
if len(receipt["joint_names"]) != len(waypoint["q_rad"]):
    raise ValueError("Final joint vector differs from the frozen name map")

world_se2 = np.asarray(selected["world_se2"], dtype=float)
initial_yaw = float(Rotation.from_quat(np.asarray(rg.R1_BASE_Q)[[1, 2, 3, 0]]).as_euler("xyz")[2])
relative = np.r_[world_se2[:2] - np.asarray(rg.R1_BASE_P[:2], dtype=float),
                 world_se2[2] - initial_yaw]
base_pose = bp.se2_pose(*relative)
scene, robot = _build_scene(planar_base=False)
dt = float(scene.get_timestep())
if not np.isclose(dt, 1. / 250.):
    raise ValueError(f"Unexpected SAPIEN timestep: {dt}")
material = scene.create_physical_material(1., .9, 0.)
supports = resolved_supports(PACKAGE, {"wooden_chair": geometry["supports"]["wooden_chair"]})
add_supports(scene, supports, material, float(geometry.get("support_height_m", .045)))
body = add_object(scene, PACKAGE, "plastic_bottle", geometry["objects"]["plastic_bottle"],
                  seat_pose, material)
robot.set_root_pose(base_pose)
joints = robot.get_active_joints()
joint_index = {joint.get_name(): i for i, joint in enumerate(joints)}
missing = set(receipt["joint_names"]) - set(joint_index)
if missing:
    raise ValueError(f"Station receipt joints missing from R1 articulation: {sorted(missing)}")
q_target = robot.get_qpos().copy()
for name, value in zip(receipt["joint_names"], waypoint["q_rad"]):
    q_target[joint_index[name]] = float(value)
robot.set_qpos(q_target)
robot.set_qvel(np.zeros_like(robot.get_qvel()))
for i, joint in enumerate(joints):
    name = joint.get_name()
    if "gripper_finger_joint" in name:
        joint.set_drive_property(stiffness=4000., damping=120., force_limit=28.)
    else:
        joint.set_drive_property(stiffness=2400., damping=150.)
    joint.set_drive_target(float(q_target[i]))

link_names = {link.get_name() for link in robot.get_links()}
right_pad_link = robot.find_link_by_name("right_gripper_link")
target_rot = Rotation.from_matrix(target_pad[:3, :3])
def actual_pad():
    T = right_pad_link.get_pose().to_transformation_matrix()
    p = T[:3, 3] + T[:3, 0] * rg.PAD_FWD
    return p, T[:3, :3]

def contact_totals():
    values = {name: {"impulse_Ns": 0., "peak_force_N": 0., "points": 0}
              for name in ("wood_bottle_load", "robot_wood", "robot_bottle_fingers",
                           "robot_bottle_gripper_body", "robot_bottle_other_link",
                           "robot_self", "robot_ground", "other")}
    pairs = {}
    for contact in scene.get_contacts():
        names = [item.get_entity().get_name() for item in contact.bodies]
        if len(names) != 2:
            continue
        pair = "|".join(sorted(names))
        mag_sum = 0.
        vertical_wood_bottle = 0.
        category = "other"
        if "plastic_bottle" in names and "wooden_chair" in names:
            category = "wood_bottle_load"
        elif "wooden_chair" in names and any(n in link_names for n in names):
            category = "robot_wood"
        elif "plastic_bottle" in names and any(n in link_names for n in names):
            robot_link = next(n for n in names if n in link_names)
            if robot_link in {"left_gripper_finger_link1", "left_gripper_finger_link2",
                              "right_gripper_finger_link1", "right_gripper_finger_link2"}:
                category = "robot_bottle_fingers"
            elif robot_link in {"left_gripper_link", "right_gripper_link"}:
                category = "robot_bottle_gripper_body"
            else:
                category = "robot_bottle_other_link"
        elif all(n in link_names for n in names):
            category = "robot_self"
        elif "ground" in names and any(n in link_names for n in names):
            category = "robot_ground"
        for point in contact.points:
            impulse = np.asarray(point.impulse, dtype=float)
            mag = float(np.linalg.norm(impulse))
            mag_sum += mag
            if category == "wood_bottle_load":
                sign = 1. if names[0] == "plastic_bottle" else -1.
                vertical_wood_bottle += max(0., sign * float(impulse[2]))
        row = values[category]
        row["impulse_Ns"] += vertical_wood_bottle if category == "wood_bottle_load" else mag_sum
        row["peak_force_N"] = max(row["peak_force_N"],
                                  (vertical_wood_bottle if category == "wood_bottle_load" else mag_sum) / dt)
        row["points"] += len(contact.points)
        pairs[pair] = pairs.get(pair, 0.) + mag_sum
    return values, pairs

steps = 500
csv_path = OUT / "station-static-runtime-r2.csv"
json_path = OUT / "station-static-runtime-r2.json"
if csv_path.exists() or json_path.exists():
    raise FileExistsError("station-static evidence output already exists")
import csv
categories = ("wood_bottle_load", "robot_wood", "robot_bottle_fingers", "robot_bottle_gripper_body",
              "robot_bottle_other_link", "robot_self", "robot_ground", "other")
header = ["step", "time_s", "object_x_m", "object_y_m", "object_z_m",
          "object_xy_drift_mm", "object_tilt_deg", "right_pad_error_mm",
          "right_pad_error_deg", "max_joint_error_deg"]
for name in categories:
    header += [name + "_impulse_Ns", name + "_peak_force_N", name + "_contact_points"]
aggregate = {name: {"impulse_Ns": 0., "peak_force_N": 0., "contact_points": 0,
                    "active_substeps": 0} for name in categories}
pairs_total = {}
object_start = body.get_pose().to_transformation_matrix()
object_positions = []
joint_errors = []
pad_errors = []
with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    for step in range(steps):
        scene.step()
        object_T = body.get_pose().to_transformation_matrix()
        object_positions.append(object_T[:3, 3].copy())
        q_actual = np.asarray(robot.get_qpos(), dtype=float)
        joint_error = float(np.degrees(np.max(np.abs(q_actual - q_target))))
        joint_errors.append(joint_error)
        pad_p, pad_R = actual_pad()
        pad_pos_error = float(np.linalg.norm(pad_p - target_pad[:3, 3]) * 1000.)
        pad_ori_error = float(np.degrees((Rotation.from_matrix(pad_R).inv() * target_rot).magnitude()))
        pad_errors.append((pad_pos_error, pad_ori_error))
        contacts, pairs = contact_totals()
        row = [step, step * dt, *object_T[:3, 3].tolist(),
               float(np.linalg.norm(object_T[:2, 3] - object_start[:2, 3]) * 1000.),
               float(np.degrees(Rotation.from_matrix(object_start[:3, :3]).inv()
                                .__mul__(Rotation.from_matrix(object_T[:3, :3])).magnitude())),
               pad_pos_error, pad_ori_error, joint_error]
        for name in categories:
            item = contacts[name]
            row += [item["impulse_Ns"], item["peak_force_N"], item["points"]]
            agg = aggregate[name]
            agg["impulse_Ns"] += item["impulse_Ns"]
            agg["peak_force_N"] = max(agg["peak_force_N"], item["peak_force_N"])
            agg["contact_points"] += item["points"]
            agg["active_substeps"] += int(item["points"] > 0)
        for pair, impulse in pairs.items():
            pairs_total[pair] = pairs_total.get(pair, 0.) + impulse
        writer.writerow(row)

object_end = body.get_pose().to_transformation_matrix()
object_positions = np.asarray(object_positions)
tail = object_positions[-250:]
q_final = np.asarray(robot.get_qpos(), dtype=float)
torso = {}
for name in (f"torso_joint{i}" for i in range(1, 5)):
    idx = joint_index[name]
    joint = joints[idx]
    qv = float(q_target[idx])
    margin = None
    try:
        limits = np.asarray(joint.get_limits(), dtype=float).reshape(-1, 2)[0]
        margin = float(np.degrees(min(qv - limits[0], limits[1] - qv)))
    except Exception:
        pass
    torso[name] = {"target_rad": qv, "final_rad": float(q_final[idx]),
                   "target_joint_limit_margin_deg": margin}
report = {
    "checkout_head": "0948a7b",
    "scope": "fixed-base, fully articulated R1 at station-exact final lowering waypoint; bottle remains dynamic and in grasp pose on wooden seat",
    "station_receipt": str(receipt_path),
    "package": str(PACKAGE.relative_to(ROOT)),
    "station": selected["station"],
    "waypoint_index": len(selected["waypoints"]) - 1,
    "waypoint_count": len(selected["waypoints"]),
    "joint_target_source": "station-exact.json:selected.waypoints[-1].q_rad mapped by joint_names",
    "runtime_gain_profile": "2400/150 arm+torso; 4000/120/28N fingers",
    "world_se2": world_se2.tolist(),
    "relative_base_command": {"dx_m": float(relative[0]), "dy_m": float(relative[1]),
                              "yaw_delta_rad": float(relative[2]), "initial_yaw_rad": initial_yaw},
    "world_T_base": base_pose.to_transformation_matrix().tolist(),
    "world_T_object_seat": seat_pose.tolist(),
    "object_pose_from_pad_error_mm": float(np.linalg.norm(object_pose_from_pad[:3, 3] - seat_pose[:3, 3]) * 1000.),
    "dt_s": dt,
    "steps": steps,
    "duration_s": steps * dt,
    "gains": {"arm_and_torso_stiffness": 2400.0, "arm_and_torso_damping": 150.0,
              "finger_stiffness": 4000., "finger_damping": 120., "finger_force_limit_N": 28.},
    "material_static_dynamic_restitution": [1., .9, 0.],
    "input_hash_checks": {name: {"actual_sha256": actual, "expected_sha256": expected,
                                 "matched": actual == expected}
                          for name, (actual, expected) in hashes.items()},
    "station_metrics": {"route_min_torso_headroom_deg": selected.get("torso_headroom_deg"),
                        "max_adjacent_joint_step_deg": selected.get("max_step_deg"),
                        "final_waypoint_torso_pitch_deg": waypoint.get("torso_pitch_deg"),
                        "final_waypoint_joint_margin_deg": waypoint.get("joint_margin_deg")},
    "torso_joint_tracking": torso,
    "final": {"object_xyz_m": object_end[:3, 3].tolist(),
              "object_delta_z_mm": float((object_end[2, 3] - object_start[2, 3]) * 1000.),
              "object_xy_drift_mm": float(np.linalg.norm(object_end[:2, 3] - object_start[:2, 3]) * 1000.),
              "object_final_second_xyz_range_mm": float(np.linalg.norm(np.ptp(tail, axis=0)) * 1000.),
              "object_tilt_deg": float(np.degrees(Rotation.from_matrix(object_start[:3, :3]).inv()
                                                  .__mul__(Rotation.from_matrix(object_end[:3, :3])).magnitude())),
              "right_pad_error_mm": pad_errors[-1][0], "right_pad_error_deg": pad_errors[-1][1],
              "max_joint_tracking_error_deg": max(joint_errors),
              "final_second_max_joint_tracking_error_deg": max(joint_errors[-250:])},
    "contacts": aggregate,
    "robot_contact_pairs_impulse_Ns": dict(sorted(pairs_total.items())),
    "substep_csv": csv_path.name,
}
json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print(json.dumps(report, indent=2, allow_nan=False))
print("WROTE", json_path, csv_path)
