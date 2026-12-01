"""Render the cached ep5 RAS source RGB cloud with depth-tested SAPIEN points."""

import json
import sys
from pathlib import Path

import numpy as np
import sapien
from PIL import Image
from sapien import render
import trimesh


def add_rgb_points(scene, vertices, rgb, radius):
    component = render.RenderPointCloudComponent(len(vertices))
    component.set_vertices(np.ascontiguousarray(vertices, dtype=np.float32))
    component.set_attribute("color", np.c_[rgb, np.ones(len(rgb))].astype(np.float32))
    component.set_attribute("scale", np.full((len(vertices), 1), radius, np.float32))
    entity = sapien.Entity()
    entity.name = "source_rgb_visual_only"
    entity.add_component(component)
    scene.add_entity(entity)


def picture(scene, camera):
    scene.update_render()
    camera.take_picture()
    return np.uint8(255 * camera.get_picture("Color")[:, :, :3].clip(0, 1))


def occlusion_probe():
    scene = sapien.Scene()
    builder = scene.create_actor_builder()
    builder.add_box_visual(pose=sapien.Pose(p=[1, 0, 0]), half_size=[.05, .15, .15],
                           material=[.2, .2, .2, 1.])
    builder.build_static(name="opaque_fixture")
    add_rgb_points(scene, [[2, 0, 0], [2, .4, 0], [.5, -.1, 0]], np.eye(3), .025)
    scene.set_ambient_light([1., 1., 1.])
    image = picture(scene, scene.add_camera("occlusion", 256, 256, 1., .02, 8.))
    colored = [int(((image[:, :, i] > 127) & (image[:, :, (i + 1) % 3] < 51)
                    & (image[:, :, (i + 2) % 3] < 51)).sum()) for i in range(3)]
    if not (colored[0] == 0 and colored[1] > 0 and colored[2] > 0):
        raise RuntimeError(f"Source points are not depth-tested: {colored}")
    return colored


def look_at(eye, target):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1], forward)
    left /= np.linalg.norm(left)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
    transform[:3, 3] = eye
    return sapien.Pose(transform)


def main(stage, out, source_frame, background=None, assets=None):
    shader = Path(sapien.__file__).parent / "vulkan_shader" / "point"
    render.set_camera_shader_dir(str(shader))
    colored = occlusion_probe()
    manifest = json.loads((stage / "scene_preview_manifest.json").read_text())
    alignment = json.loads((stage / "coordinate_alignment.json").read_text())
    scale = manifest["visualization_scale_factor"]
    if background is None:
        origin = np.array(alignment["R"]) @ np.array(alignment["method_detail"]["floor_centroid"]) + alignment["t"]
        shift = -origin * scale
        background = stage / "source_rgb_points_estimated_m_visual_only.ply"
        floor_visual = stage / "floor_visual_estimated_m.glb"
    else:
        audit = json.loads((assets / "scene_audit.json").read_text())
        shift = np.r_[audit["world_shift_xy"], 0.]
        scale = audit["registration"]["scale"]
        floor_visual = assets / "floor_stage2_z0_visual.glb"
    row = manifest["source_frames"].index(source_frame)
    cloud = trimesh.load(background, process=False)
    vertices = cloud.vertices[::4]
    colors = cloud.colors[::4, :3].astype(np.float32) / 255.
    linear_rgb = np.where(colors <= .04045, colors / 12.92, ((colors + .055) / 1.055) ** 2.4)

    scene = sapien.Scene()
    scene.set_ambient_light([.95, .95, .95])
    add_rgb_points(scene, vertices, linear_rgb, .006)
    floor = scene.create_actor_builder()
    floor.add_visual_from_file(str(floor_visual))
    floor.build_static(name="z0_floor_visual")
    if assets is not None:
        for name in ("table", "chair"):
            builder = scene.create_actor_builder()
            builder.add_visual_from_file(str(assets / f"{name}.obj"))
            builder.build_static(name=f"{name}_support_preview")
    source_image = np.asarray(Image.open(stage / "color" / f"{row}.jpg").convert("RGB"))
    height, width = source_image.shape[:2]
    source_view = scene.add_camera("source_pose", width, height, 1., .03, 30.)
    K = np.loadtxt(stage / "intrinsic.txt")
    source_view.set_perspective_parameters(.03, 30., K[0, 0], K[1, 1], K[0, 2], K[1, 2], K[0, 1])
    w2c = np.loadtxt(stage / "extrinsics" / f"{row}.txt")
    c2w = np.linalg.inv(w2c)
    # SAPIEN local axes are forward/left/up. OpenCV uses right/down/forward.
    cv_from_sapien = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
    c2w[:3, :3] = c2w[:3, :3] @ cv_from_sapien
    c2w[:3, 3] = c2w[:3, 3] * scale + shift
    source_view.entity.set_pose(sapien.Pose(c2w))
    point_view = picture(scene, source_view)

    overview = scene.add_camera("room_overview", width, height, .85, .03, 30.)
    center = np.median(vertices, axis=0)
    overview.entity.set_pose(look_at(center + [3.0, -3.5, 2.6], center))
    overview_view = picture(scene, overview)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([source_image, point_view, overview_view], axis=1)).save(
        out / "source_cloud_sapien.png")
    result = dict(source_frame=source_frame, map_row=row, rendered_point_count=len(vertices),
                  depth_probe_rgb_pixel_counts=colored, floor_z_m=0.,
                  support_asset_dir=str(assets) if assets else None,
                  source_background=str(background),
                  scope="Stage2 cached source map with estimated metric scale. Renderer-only diagnostic.")
    (out / "source_cloud_render.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), *(Path(arg) for arg in sys.argv[4:]))
