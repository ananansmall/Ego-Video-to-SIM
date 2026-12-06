#!/usr/bin/env python3
"""Build and check the synthetic front-to-rear cup fixture with SAPIEN."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import sapien.core as sapien
import sapien.render as sapienr
import trimesh

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "outputs/experiments/agent3-station-20261203/cup-tables"
sys.path[:0] = [str(ROOT / "pipeline/shared"), str(ROOT / "pipeline/agent3/stage2")]
from cb_large_range_sim import rg

HAND_SHA = "1df12c3ecd2bea6a4e6018501132e935ed7f0d42fa18b5cc70f0d3f70cc158ee"
SUPPORTS = {
    "table_front": {"center": [0.2, 0.65, 0.72], "half_extents": [0.35, 0.25], "yaw": 0.0},
    "table_rear": {"center": [0.2, -0.65, 0.72], "half_extents": [0.35, 0.25], "yaw": 0.0},
}
STATIONS = [
    {"support_id": "table_front", "world_se2": [0.2, -0.1, np.pi / 2],
     "target_object_center_xyz_m": [0.2, 0.55, 0.79], "event": "grasp"},
    {"support_id": "table_rear", "world_se2": [0.2, 0.1, 3 * np.pi / 2],
     "target_object_center_xyz_m": [0.2, -0.55, 0.79], "event": "set_down"},
]
PHASE_SOURCE = {
    "close": "scripted_reference",
    "hold": "scripted_reference",
    "lift": "scripted_reference",
    "turn": "scripted_reference",
    "lower": "scripted_reference",
    "support": "scripted_reference",
    "open": "scripted_reference",
    "withdraw": "scripted_reference",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cup_meshes(out):
    """Export an open cup with a handle; keep collision to the measured body cylinder."""
    n = 32
    outer_r, inner_r, half_h, floor_t = 0.033, 0.027, 0.07, 0.006
    angles = np.arange(n) * (2 * np.pi / n)
    rings = []
    for radius, z in ((outer_r, -half_h), (outer_r, half_h),
                      (inner_r, -half_h + floor_t), (inner_r, half_h)):
        rings.append(np.column_stack((radius * np.cos(angles), radius * np.sin(angles),
                                      np.full(n, z))))
    vertices = np.vstack((*rings, [[0., 0., -half_h], [0., 0., -half_h + floor_t]]))
    faces = []
    for i in range(n):
        j = (i + 1) % n
        o0, o1, i0, i1 = (k * n for k in range(4))
        faces.extend(((o0+i, o0+j, o1+j), (o0+i, o1+j, o1+i),
                      (i0+i, i1+j, i0+j), (i0+i, i1+i, i1+j),
                      (o1+i, o1+j, i1+j), (o1+i, i1+j, i1+i),
                      (o0+i, i0+i, i0+j), (o0+i, i0+j, o0+j),
                      (4*n, o0+j, o0+i),
                      (4*n+1, i0+i, i0+j)))
    body = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)
    handle = trimesh.creation.torus(major_radius=0.04, minor_radius=0.007,
                                    major_sections=32, minor_sections=8)
    handle.apply_transform(np.array([[1., 0., 0., 0.], [0., 0., -1., 0.],
                                     [0., 1., 0., 0.], [0., 0., 0., 1.]]))
    handle.apply_translation([0.04, 0., 0.])
    visual = trimesh.util.concatenate((body, handle))
    visual.export(out / "cup_visual.obj")
    cylinder = trimesh.creation.cylinder(radius=outer_r, height=2 * half_h, sections=32)
    cylinder.export(out / "cup_collision.obj")
    Image.new("RGB", (8, 8), (54, 137, 176)).save(out / "cup_texture.png")
    return visual.bounds.tolist(), cylinder.bounds.tolist()


def phase_ranges(phases):
    ranges, start = [], 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            ranges.append({"phase_id": len(ranges), "label": str(phases[start]),
                           "frame_start": start, "frame_end": i - 1,
                           "motion_source": PHASE_SOURCE[str(phases[start])]})
            start = i
    return ranges


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    hand_path = out / "hand_targets.npz"
    if not hand_path.is_file():
        source_hand = Path(__file__).with_name("hand_targets.npz")
        if not source_hand.is_file():
            raise FileNotFoundError(f"Canonical synthetic R1 hand input is missing: {source_hand}")
        shutil.copyfile(source_hand, hand_path)
    hand_hash = sha256(hand_path)
    if hand_hash != HAND_SHA:
        raise ValueError(f"Hand target hash changed: expected {HAND_SHA}, got {hand_hash}")
    with np.load(hand_path, allow_pickle=False) as hand:
        required = {"T_world_pad", "T_world_object", "base_reference_se2",
                    "grip_aperture_m", "video_fps", "phase"}
        if not required.issubset(hand.files):
            raise ValueError(f"Hand targets are missing {sorted(required - set(hand.files))}")
        phases = hand["phase"].astype(str)
        objects = np.asarray(hand["T_world_object"], dtype=float)
        bases = np.asarray(hand["base_reference_se2"], dtype=float)
        if objects.shape != (156, 4, 4) or bases.shape != (156, 3):
            raise ValueError("Expected the 156-row independently generated R1 turn target")
        if not np.allclose(objects[0, :3, 3], [0.2, 0.55, 0.79], atol=1e-8):
            raise ValueError("Front cup pose differs from the measured FK hand input")
        if not np.allclose(objects[-1, :3, 3], [0.2, -0.55, 0.79], atol=1e-8):
            raise ValueError("Rear cup pose differs from the measured FK hand input")
        if not np.allclose(bases[0], STATIONS[0]["world_se2"], atol=1e-8) or not np.allclose(
                bases[-1], STATIONS[1]["world_se2"], atol=1e-8):
            raise ValueError("Station poses differ from the hand target path")
    visual_bounds, collision_bounds = cup_meshes(out)
    geometry = {
        "frame": "world Z-up; metres; world_se2 yaw in radians",
        "support_height_m": 0.045,
        "supports": SUPPORTS,
        "objects": {
            "cup_synthetic": {
                "mesh": "cup_visual.obj",
                "collision_mesh": "cup_collision.obj",
                "texture": "cup_texture.png",
                "mass_kg": 0.09,
                "shape": "hollow cylindrical cup with a loop handle",
                "collision_proxy": "solid cylindrical cup body; visual handle is excluded from the collision hull",
                "visual_bounds_xyz_m": visual_bounds,
                "collision_bounds_xyz_m": collision_bounds,
            }
        },
        "task": "synthetic cup from front table to rear table with a 180 degree R1 turn",
        "support_timeline_source": "synthetic hand target phases; physical support is verified separately from contacts",
    }
    (out / "geometry.json").write_text(json.dumps(geometry, indent=2, allow_nan=False) + "\n")
    ranges = phase_ranges(phases)
    waypoints = {
        "task_id": "cup_front_to_rear_180_turn",
        "object_id": "cup_synthetic",
        "frame": "world Z-up; metres; world_se2 yaw in radians",
        "stations": STATIONS,
        "payload_bound_radius_m": 0.115,
        "carry_local_xyz_m": [[0.65, 0.0, 1.0]],
        "waypoints": [
            {"id": "front_grasp", "phase": "close", "support_id": "table_front",
             "target_xy_m": [0.2, 0.55], "target_object_center_xyz_m": [0.2, 0.55, 0.79],
             "station_world_se2": STATIONS[0]["world_se2"]},
            {"id": "rear_set_down", "phase": "support", "support_id": "table_rear",
             "target_xy_m": [0.2, -0.55], "target_object_center_xyz_m": [0.2, -0.55, 0.79],
             "station_world_se2": STATIONS[1]["world_se2"]},
        ],
        "replay_phases": ranges,
        "coverage": {
            "reference_motion": "hand_targets.npz is an independently generated scripted R1 target; not measured physics",
            "settle_checks": "dynamic cup pose, contact impulse, upright angle, and drift are measured by SAPIEN",
            "unsupported_control": "table visuals remain while all support collisions and the floor are removed",
        },
    }
    (out / "task_waypoints.json").write_text(json.dumps(waypoints, indent=2, allow_nan=False) + "\n")
    provenance = {
        "hand_targets_sha256": hand_hash,
        "hand_targets_source": "pipeline/agent3/test/cup_tables/hand_targets.npz",
        "hand_targets_keys": ["T_world_pad", "T_world_object", "base_reference_se2",
                              "grip_aperture_m", "video_fps", "phase"],
        "hand_target_rows": 156,
        "frame_ids": "implicit 0..155 row indices; no captured source video",
        "motion_status": "synthetic planned reference, separate from the physical settle measurements",
        "prior_cylinder_proxy_run": {
            "hand_sha256": HAND_SHA,
            "geometry_sha256": "e0ffa79096134be5a99b349c895513ef19532b497f1be128413f626149de1c8b",
            "actual_yaw_change_deg": 179.9893035888672,
            "rear_independent_s": 3.2,
            "robot_support_collision_substeps": 0,
            "status": "prior run used the same 0.066 m diameter, 0.14 m high body cylinder; this fixture reruns its settle with a separate visual mesh and collision proxy",
        },
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"geometry": str(out / "geometry.json"), "geometry_sha256": sha256(out / "geometry.json"),
                      "visual_mesh": str(out / "cup_visual.obj"), "visual_sha256": sha256(out / "cup_visual.obj"),
                      "collision_mesh": str(out / "cup_collision.obj"), "collision_sha256": sha256(out / "cup_collision.obj"),
                      "hand_targets": str(hand_path), "hand_sha256": hand_hash,
                      "phases": ranges}, indent=2))
    return geometry, waypoints


def add_box(scene, name, center, half, render_material, collision_material=None):
    builder = scene.create_actor_builder()
    if collision_material is not None:
        builder.add_box_collision(half_size=list(half), material=collision_material)
    builder.add_box_visual(half_size=list(half), material=render_material)
    actor = builder.build_static(name=name)
    actor.set_pose(sapien.Pose(p=list(center)))
    return actor


def add_tables(scene, geometry, *, collisions, legs=True):
    physics = scene.create_physical_material(0.9, 0.7, 0.0)
    top_mat = sapienr.RenderMaterial(base_color=[0.55, 0.37, 0.22, 1.0], metallic=0.0, roughness=0.85)
    leg_mat = sapienr.RenderMaterial(base_color=[0.30, 0.22, 0.16, 1.0], metallic=0.0, roughness=0.9)
    top_h = float(geometry["support_height_m"])
    for name, support in geometry["supports"].items():
        x, y, top = map(float, support["center"])
        hx, hy = map(float, support["half_extents"][:2])
        add_box(scene, name, [x, y, top - top_h / 2], [hx, hy, top_h / 2], top_mat,
                physics if collisions else None)
        if legs:
            leg_h = top - top_h
            for ix, iy in ((-1,-1), (-1,1), (1,-1), (1,1)):
                add_box(scene, f"{name}_leg_{ix}_{iy}",
                        [x + ix * (hx - 0.035), y + iy * (hy - 0.035), leg_h / 2],
                        [0.035, 0.035, leg_h / 2], leg_mat,
                        physics if collisions else None)


def add_cup(scene, out, geometry, position, *, visual_color=(0.16, 0.46, 0.64, 1.0)):
    oid, data = next(iter(geometry["objects"].items()))
    builder = scene.create_actor_builder()
    builder.set_physx_body_type("dynamic")
    material = scene.create_physical_material(0.9, 0.7, 0.0)
    builder.add_convex_collision_from_file(str(out / data["collision_mesh"]), material=material)
    render_material = sapienr.RenderMaterial(base_color=list(visual_color), metallic=0.0, roughness=0.8)
    builder.add_visual_from_file(str(out / data["mesh"]), material=render_material)
    cup = builder.build(name=oid)
    cup.set_pose(sapien.Pose(p=list(position)))
    for component in cup.get_components():
        if hasattr(component, "mass"):
            component.mass = float(data["mass_kg"])
            component.linear_damping = 0.03
            component.angular_damping = 0.08
    return cup


def set_velocity(body, *, linear=None, angular=None):
    dynamic = next(component for component in body.get_components()
                   if hasattr(component, "set_linear_velocity"))
    if linear is not None:
        dynamic.set_linear_velocity(np.asarray(linear, dtype=float))
    if angular is not None:
        dynamic.set_angular_velocity(np.asarray(angular, dtype=float))


def add_waypoint(scene, xyz, color, name):
    builder = scene.create_actor_builder()
    builder.add_sphere_visual(radius=0.022, material=sapienr.RenderMaterial(base_color=[*color, 1.0]))
    marker = builder.build_static(name=name)
    marker.set_pose(sapien.Pose(p=list(xyz)))
    return marker


def setup_camera(scene):
    camera = scene.add_camera("cup_fixture_camera", 720, 450, np.deg2rad(46), 0.02, 20.0)
    camera.set_entity_pose(rg.look_at_pose(np.array([2.0, -1.85, 1.55]), np.array([0.2, 0.0, 0.47])))
    return camera


def capture(scene, camera, label, *, fps_note="SAPIEN renderer"):
    scene.update_render()
    camera.take_picture()
    rgb = np.uint8(np.clip(camera.get_picture("Color")[:, :, :3] * 255, 0, 255))
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 47), fill=(15, 22, 29))
    draw.text((10, 7), f"{fps_note} | {label}", fill=(255, 255, 255))
    draw.text((10, 27), "BLUE: front grasp    ORANGE: rear set-down", fill=(205, 220, 232))
    return image


def engine_scene(*, with_ground):
    scene = sapien.Scene()
    scene.set_timestep(1 / 250)
    if with_ground:
        scene.add_ground(0)
    scene.default_physical_material = scene.create_physical_material(0.5, 0.5, 0.0)
    scene.set_ambient_light([0.90, 0.90, 0.90])
    scene.add_directional_light([0.3, 0.4, -1.0], [0.40, 0.40, 0.40], shadow=True)
    return scene


def cup_pose(matrix):
    rotation = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return sapien.Pose(p=matrix[:3, 3].tolist(), q=rotation[[3, 0, 1, 2]].tolist())


def contacts(scene, cup_name, support_names):
    totals = {name: 0.0 for name in support_names}
    for contact in scene.get_contacts():
        names = [body.get_entity().get_name() for body in contact.bodies]
        if cup_name not in names:
            continue
        other = names[1 - names.index(cup_name)]
        if other in totals:
            totals[other] += sum(abs(float(point.impulse[2])) for point in contact.points)
    return totals


def settle(scene, cup, support_id, start_pose, label, camera, frames, rows, *, n_steps=500):
    cup.set_pose(sapien.Pose(p=list(start_pose)))
    set_velocity(cup, linear=np.zeros(3), angular=np.zeros(3))
    positions, orientations, support_steps, loads = [], [], 0, 0.0
    for step in range(n_steps + 1):
        if step:
            scene.step()
        pose = cup.get_pose().to_transformation_matrix()
        load = contacts(scene, "cup_synthetic", (support_id,))[support_id]
        support_steps += int(load > 1e-8)
        loads += load
        positions.append(pose[:3, 3].copy())
        orientations.append(pose[:3, :3].copy())
        rows.append({"record_type": "measured_physics", "source_frame": "", "phase": label,
                     "motion_source": "sapien_dynamic_contact", "physics_step": step,
                     "sim_time_s": step / 250, "base_x_m": "", "base_y_m": "", "base_yaw_rad": "",
                     "object_x_m": pose[0, 3], "object_y_m": pose[1, 3], "object_z_m": pose[2, 3],
                     "support_id": support_id if load > 1e-8 else "", "support_vertical_impulse_Ns": load})
        if step == 0 or step % 12 == 0 or step == n_steps:
            frames.append(capture(scene, camera, f"MEASURED PHYSICS | {label} | t={step/250:.2f}s"))
    positions = np.asarray(positions)
    tail = positions[-50:]
    drift = float(np.linalg.norm(tail - positions[-1], axis=1).max())
    z_axis = orientations[-1][:, 2]
    upright = float(np.rad2deg(np.arccos(np.clip(z_axis @ np.array([0.,0.,1.]), -1., 1.))))
    tail_support = sum(1 for row in rows[-50:] if row["phase"] == label and row["support_vertical_impulse_Ns"] > 1e-8)
    final_bottom_error = abs(float(positions[-1, 2] - 0.07 - SUPPORTS[support_id]["center"][2]))
    passed = final_bottom_error <= 0.002 and drift <= 0.001 and upright <= 2.0 and tail_support >= 45
    return {"passed": bool(passed), "support_id": support_id, "steps": n_steps,
            "physics_dt_s": 1/250, "final_object_center_xyz_m": positions[-1].tolist(),
            "final_bottom_to_table_top_error_m": final_bottom_error,
            "max_position_drift_last_50_steps_m": drift, "final_upright_error_deg": upright,
            "support_contact_steps": int(support_steps), "support_contact_steps_last_50": int(tail_support),
            "cumulative_vertical_impulse_Ns": float(loads), "scope": "dynamic cup body against one physical tabletop collider"}


def negative_control(out, geometry, frames, rows, n_steps=55):
    scene = engine_scene(with_ground=False)
    add_tables(scene, geometry, collisions=False)
    front = SUPPORTS["table_front"]
    add_waypoint(scene, [0.2, 0.55, 0.748], [0.12,0.42,0.93], "front_waypoint")
    add_waypoint(scene, [0.2, -0.55, 0.748], [1.0,0.38,0.12], "rear_waypoint")
    cup = add_cup(scene, out, geometry, [0.2, 0.55, 0.96], visual_color=(0.18,0.48,0.72,1))
    camera = setup_camera(scene)
    positions = []
    support_hits = 0
    for step in range(n_steps + 1):
        if step:
            scene.step()
        pose = cup.get_pose().to_transformation_matrix()
        hits = contacts(scene, "cup_synthetic", ("table_front", "table_rear"))
        support_hits += int(any(v > 1e-8 for v in hits.values()))
        positions.append(pose[:3, 3].copy())
        rows.append({"record_type": "measured_physics", "source_frame": "", "phase": "no_support_negative",
                     "motion_source": "sapien_dynamic_contact_no_support", "physics_step": step,
                     "sim_time_s": step / 250, "base_x_m": "", "base_y_m": "", "base_yaw_rad": "",
                     "object_x_m": pose[0, 3], "object_y_m": pose[1, 3], "object_z_m": pose[2, 3],
                     "support_id": "", "support_vertical_impulse_Ns": 0.0})
        if step == 0 or step % 2 == 0 or step == n_steps:
            frames.append(capture(scene, camera, f"NEGATIVE CONTROL | no support collision | t={step/250:.2f}s"))
    positions = np.asarray(positions)
    t = np.arange(min(16, len(positions))) / 250
    acceleration = float(2 * np.polyfit(t, positions[:len(t), 2], 2)[0])
    fall = float(positions[0, 2] - positions[-1, 2])
    result = {"passed": bool(support_hits == 0 and abs(acceleration + 9.81) <= 0.08 and fall > 0.15),
              "visual_tables_present": True, "support_colliders_present": False, "ground_present": False,
              "support_contact_steps": int(support_hits), "free_fall_acceleration_z_m_s2": acceleration,
              "drop_distance_m": fall, "steps": n_steps, "physics_dt_s": 1/250,
              "scope": "cup falls through rendered table surfaces with all table and ground collision removed"}
    return result


def run(out):
    geometry, waypoints = prepare(out)
    with np.load(out / "hand_targets.npz", allow_pickle=False) as hand:
        object_track = np.asarray(hand["T_world_object"], dtype=float)
        base_track = np.asarray(hand["base_reference_se2"], dtype=float)
        phase = hand["phase"].astype(str)
    rows, frames = [], []
    scene = engine_scene(with_ground=True)
    add_tables(scene, geometry, collisions=True)
    add_waypoint(scene, [0.2, 0.55, 0.748], [0.12,0.42,0.93], "front_waypoint")
    add_waypoint(scene, [0.2, -0.55, 0.748], [1.0,0.38,0.12], "rear_waypoint")
    camera = setup_camera(scene)
    cup = add_cup(scene, out, geometry, [0.2, 0.55, 0.96])
    positive_front = settle(scene, cup, "table_front", [0.2, 0.55, 0.96],
                            "front_drop_settle", camera, frames, rows)

    set_velocity(cup, linear=np.zeros(3), angular=np.zeros(3))
    for i, (object_pose, base, label) in enumerate(zip(object_track, base_track, phase, strict=True)):
        cup.set_pose(cup_pose(object_pose))
        set_velocity(cup, linear=np.zeros(3), angular=np.zeros(3))
        rows.append({"record_type": "reference", "source_frame": i, "phase": str(label),
                     "motion_source": "scripted_reference_no_physics_step", "physics_step": "",
                     "sim_time_s": "", "base_x_m": base[0], "base_y_m": base[1], "base_yaw_rad": base[2],
                     "object_x_m": object_pose[0, 3], "object_y_m": object_pose[1, 3],
                     "object_z_m": object_pose[2, 3], "support_id": "table_front" if i < 42 else "table_rear" if i >= 106 else "",
                     "support_vertical_impulse_Ns": ""})
        if i == 0 or i % 3 == 0 or i == len(object_track) - 1:
            frames.append(capture(scene, camera,
                                  f"SCRIPTED REFERENCE | row {i:03d} | {label} | no dynamics step"))
    positive_rear = settle(scene, cup, "table_rear", [0.2, -0.55, 0.96],
                           "rear_drop_settle", camera, frames, rows)
    negative = negative_control(out, geometry, frames, rows)

    csv_path = out / "replay.csv"
    columns = ("record_type", "source_frame", "phase", "motion_source", "physics_step", "sim_time_s",
               "base_x_m", "base_y_m", "base_yaw_rad", "object_x_m", "object_y_m", "object_z_m",
               "support_id", "support_vertical_impulse_Ns")
    import csv
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    gif_path = out / "cup_tables_simulated.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=120, loop=0, optimize=True)
    metrics = {
        "scene": "synthetic two-table cup fixture",
        "simulator": "SAPIEN PhysX dynamic actors and SAPIEN camera renderer",
        "frame": "world Z-up; metres; physics dt 0.004 s",
        "reference_motion": {"source": "hand_targets.npz", "sha256": sha256(out / "hand_targets.npz"),
                             "rows": int(len(object_track)), "phases": waypoints["replay_phases"],
                             "status": "scripted reference; cup poses are assigned directly for the route visualization"},
        "physical_front_settle": positive_front,
        "physical_rear_settle": positive_rear,
        "no_support_negative": negative,
        "gif": {"path": gif_path.name, "frames": len(frames),
                "camera": "actual SAPIEN scene camera; waypoints are 3D markers and phase labels are overlaid"},
        "coverage": {"R1 grasp/turn execution": "separate controller test; this fixture does not infer it from scripted frames",
                     "cup settling": "measured dynamic physics and support contact impulses",
                     "unsupported control": "measured free fall with rendered tables but no table or floor collision"},
    }
    (out / "settle_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"positive_front": positive_front, "positive_rear": positive_rear,
                      "no_support_negative": negative, "gif": str(gif_path), "csv": str(csv_path)}, indent=2))
    if not positive_front["passed"] or not positive_rear["passed"] or not negative["passed"]:
        raise SystemExit("cup physical settle check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.output.resolve())
    else:
        run(args.output.resolve())
