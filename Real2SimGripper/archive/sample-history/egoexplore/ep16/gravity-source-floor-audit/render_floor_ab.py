"""Compare frozen file-015 R1 poses with and without source floor pixels."""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import sapien.core as sapien
import trimesh
from scipy.spatial.transform import Rotation


def render():
    repo = Path(sys.argv[1])
    output = Path(sys.argv[2])
    ep = repo / "examples/egoexplore/ep16"
    frozen = ep / "file015-rack-root-audit/aligned-preview"
    stage = ep / "stage0-replay"
    control = repo.with_name(repo.name + "-file015-release") / "examples/egoexplore/file015_control"
    sys.path.insert(0, str(control))
    from plan_file015_ik import JOINT_NAMES, csv_names, robot_context

    urdf = Path("/tmp/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf")
    scene, robot, _, rg = robot_context(repo, urdf)
    frame = 4326
    with np.load(frozen / "planned_trace.npz", allow_pickle=False) as trace:
        i, = np.flatnonzero(trace["src_frames"] == frame)
        base = trace["base_se2"][i]
        object_pose = trace["T_world_object"][i]
        grip = trace["grip"][i]
    with (frozen / "ik.csv").open(newline="") as stream:
        row = next(row for row in csv.DictReader(stream) if int(row["source_frame"]) == frame)
    joints = {joint.get_name(): i for i, joint in enumerate(robot.get_active_joints())}
    qpos = robot.get_qpos()
    qpos[[joints[name] for name in JOINT_NAMES]] = [float(row[name]) for name in csv_names()]
    qpos[[joints[f"right_gripper_finger_joint{i}"] for i in (1, 2)]] = grip
    qpos[[joints[f"left_arm_joint{i}"] for i in range(1, 7)]] = rg.R1_LEFT_START
    qpos[[joints[f"left_gripper_finger_joint{i}"] for i in (1, 2)]] = .045
    yaw = base[2]
    robot.set_root_pose(sapien.Pose(p=[*base[:2], 0.], q=[np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]))
    robot.set_qpos(qpos)
    builder = scene.create_actor_builder()
    builder.add_visual_from_file(str(stage / "bottle_metric.glb"))
    bottle = builder.build_kinematic(name="observed_bottle")
    rotation = Rotation.from_matrix(object_pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
    bottle.set_pose(sapien.Pose(p=object_pose[:3, 3], q=rotation))
    camera = scene.add_camera("compare", 640, 480, np.deg2rad(58), .02, 30.)
    center = np.r_[.5 * (base[:2] + object_pose[:2, 3]), .67]
    camera.entity.set_pose(rg.look_at_pose(center + [-1.9, -2.2, 1.25], center))

    def screenshot(xyz, rgb):
        room = sapien.Entity()
        component = sapien.render.RenderPointCloudComponent()
        component.set_vertices(np.ascontiguousarray(xyz, dtype=np.float32))
        component.set_attribute("color", np.c_[rgb.astype(np.float32) / 255., np.ones(len(xyz), np.float32)])
        component.set_attribute("scale", np.full((len(xyz), 1), .0225, np.float32))
        room.add_component(component)
        scene.add_entity(room)
        scene.update_render()
        camera.take_picture()
        rgb_image = np.uint8(255 * np.clip(camera.get_picture("Color")[:, :, :3], 0, 1))
        scene.remove_entity(room)
        return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    with np.load(stage / "scene_points_clean.npz", allow_pickle=False) as clean:
        static_xyz, static_rgb = clean["xyz"], clean["rgb"]
        before = screenshot(static_xyz, static_rgb)
    walls = [entity for entity in scene.entities if entity.name == "wall"]
    for entity in walls:
        scene.remove_entity(entity)
    with np.load(stage / "scene_points.npz", allow_pickle=False) as raw:
        xyz, rgb = raw["xyz"], raw["rgb"]
        floor = (np.linalg.norm(xyz[:, :2] - base[:2], axis=1) <= 2.5) & (np.abs(xyz[:, 2]) <= .025)
        # Flat color tiles keep floor points from appearing as upright billboards in the view.
        size = .035
        cells, index = np.unique(np.floor(xyz[floor, :2] / size), axis=0, return_index=True)
        quad = cells[:, None, :] * size + np.array([[0., 0.], [size, 0.], [size, size], [0., size]])
        vertices = np.c_[quad.reshape(-1, 2), np.full(4 * len(cells), .001)]
        faces = (4 * np.arange(len(cells))[:, None] + [0, 1, 2, 0, 2, 3]).reshape(-1, 3)
        grid = (cells - cells.min(axis=0)).astype(int)
        width, height = grid.max(axis=0) + 1
        texture = np.zeros((height, width, 3), np.uint8)
        texture[height - 1 - grid[:, 1], grid[:, 0]] = rgb[floor][index]
        texture_path = output / "observed_floor_color.png"
        if not cv2.imwrite(str(texture_path), cv2.cvtColor(texture, cv2.COLOR_RGB2BGR)):
            raise RuntimeError("Cannot write source floor colors")
        uv = np.repeat((grid + .5) / [width, height], 4, axis=0)
        floor_path = output / "observed_floor_color.glb"
        visual = trimesh.visual.TextureVisuals(uv=uv)
        trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False).export(floor_path)
        floor_builder = scene.create_actor_builder()
        floor_builder.add_visual_from_file(str(floor_path), material=rg._textured_render_material(str(texture_path)))
        floor_builder.build_static(name="observed_floor_color")
        after = screenshot(static_xyz, static_rgb)

    provenance = json.loads((stage / "stage0_provenance.json").read_text())
    capture = cv2.VideoCapture(provenance["source"])
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, rgb_source = capture.read()
    capture.release()
    if not ok:
        raise ValueError("Cannot decode the frozen source frame")
    natural = np.zeros_like(before)
    natural[78:402] = cv2.resize(rgb_source, (640, 324), interpolation=cv2.INTER_AREA)
    labels = ["Source F4326", "Old crop and default wall", "Source points + floor samples | z=0 plane"]
    for picture, label in zip((natural, before, after), labels):
        cv2.rectangle(picture, (0, 0), (639, 34), (24, 25, 29), -1)
        cv2.putText(picture, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .61, (245, 245, 245), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output / "file015_floor_ab.jpg"), np.hstack((natural, before, after))):
        raise RuntimeError("Cannot write the A/B comparison")

    probe_builder = scene.create_actor_builder()
    radius = .025
    probe_builder.add_sphere_collision(radius=radius)
    probe = probe_builder.build(name="floor_probe")
    probe.set_pose(sapien.Pose(p=[base[0] + 1.7, base[1] + 1., .24]))
    for _ in range(250):
        scene.step()
    contact_names = set()
    for contact in scene.get_contacts():
        names = {body.get_entity().get_name() for body in contact.bodies}
        if "floor_probe" in names and any(np.linalg.norm(point.impulse) > 1e-8 for point in contact.points):
            contact_names.update(names - {"floor_probe"})
    bottom_mm = float(1000 * (probe.get_pose().p[2] - radius))
    if abs(bottom_mm) > 1. or "ground" not in contact_names:
        raise RuntimeError(f"z=0 floor probe failed: {bottom_mm:.3f} mm, {contact_names}")
    report = dict(source_frame=frame, original_static_points=len(static_xyz), source_floor_band_points=int(floor.sum()),
                  rendered_floor_tiles=len(cells),
                  removed_default_wall_count=len(walls), scope="same frozen R1 and bottle pose; render-only A/B",
                  floor_probe_bottom_mm=bottom_mm, floor_probe_support=sorted(contact_names))
    (output / "floor_ab.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    render()
