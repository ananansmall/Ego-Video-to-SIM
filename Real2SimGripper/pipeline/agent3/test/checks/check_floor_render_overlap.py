"""Compare the floor visual with and without the simulator's coplanar drawing."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from audit_head_visibility import build_head_scene
from render_multicontact import underlay_coplanar_ground_visual
from replay_multicontact import asset, rg, sapien


def check(package, capture, support, out):
    geometry = json.loads((package / "geometry.json").read_text())
    with np.load(capture, allow_pickle=False) as trace:
        rows = np.flatnonzero((trace["support_ids"] == support) & trace["base_settled"])
        if not len(rows):
            raise ValueError("No settled trace row at requested support")
        row = int(rows[0])
        joints = trace["q_actual"][row]
        pose = trace["actual_object"][row]
        source_frame = int(trace["source_frames"][row])
        pair_hash = str(trace["loaded_pair_sha256"])
    pair_path = package / "paired_targets.npz"
    if hashlib.sha256(pair_path.read_bytes()).hexdigest() != pair_hash:
        raise ValueError("Capture uses another pair")
    with np.load(pair_path, allow_pickle=False) as pair:
        object_id = str(pair["object_ids"][0])
    scene, robot, _, _ = build_head_scene(package, geometry, object_id, pose, floor_underlay=False)
    robot.set_root_pose(sapien.Pose())
    robot.set_qpos(joints)
    plane, = [a for a in scene.get_all_actors() if a.name == "ground"]
    world_mesh, = [a for a in scene.get_all_actors() if a.name == "source_scene_visual"]
    drawing, = [c for c in plane.components if hasattr(c, "render_shapes")]
    collision, = [c for c in plane.components if hasattr(c, "get_collision_shapes")]
    plane_shape, = collision.get_collision_shapes()
    original_collider = plane_shape.get_local_pose().to_transformation_matrix()
    np.testing.assert_allclose(original_collider[:3, 3], [0., 0., 0.], atol=1e-10)
    center = np.array(geometry["supports"][support]["center"])
    center[2] = .12
    out.mkdir()
    canvas = Image.new("RGB", (960, 2 * 290), "#18212e")
    labels = ImageDraw.Draw(canvas)
    cameras = []
    for view, offset in enumerate(([-.95, -.42, .14], [1.15, -.78, .55])):
        camera = scene.add_camera(f"floor_{view}", 480, 260, .8, .025, 10.)
        camera.entity.set_pose(rg.look_at_pose(center + offset, center))
        cameras.append(camera)
        labels.text((0, view*290+9), "A: Ground visual + reconstructed GLB floor", fill="white")
        labels.text((480, view*290+9), "B: GLB floor + visual underlay | same PhysX plane", fill="white")

    def capture(column):
        masks = []
        scene.update_render()
        for view, camera in enumerate(cameras):
            camera.take_picture()
            masks.append(camera.get_picture("Segmentation")[:, :, 1].copy())
            color = 255*np.clip(camera.get_picture("Color")[:, :, :3], 0, 1)
            canvas.paste(Image.fromarray(color.astype(np.uint8)), (column*480, view*290+30))
        return masks

    support_mesh = asset(package, geometry["supports"][support]["collision_mesh"])
    assert not underlay_coplanar_ground_visual(scene, support_mesh)
    baseline = capture(0)
    assert underlay_coplanar_ground_visual(scene, asset(package, geometry["scene_visual"]))
    override = capture(1)
    assert drawing.visibility == 0.
    underlay, = [actor for actor in scene.entities if actor.name == "ground_visual_underlay"]
    observations = {}
    for view, (before, after) in enumerate(zip(baseline, override)):
        ground_pixels = before == plane.per_scene_id
        observations[f"view_{view}"] = dict(
            ground_visual_pixels=int(ground_pixels.sum()),
            ground_pixels_replaced_by_glb=int(np.sum(ground_pixels & (after == world_mesh.per_scene_id))),
            visual_underlay_pixels=int(np.sum(after == underlay.per_scene_id)),
            source_mesh_pixels_without_coplanar_ground=int(np.sum(after == world_mesh.per_scene_id)))
        assert not np.any(after == plane.per_scene_id)
    np.testing.assert_array_equal(plane_shape.get_local_pose().to_transformation_matrix(), original_collider)
    assert any(v["ground_pixels_replaced_by_glb"] > 0 for v in observations.values())
    assert any(v["visual_underlay_pixels"] > 0 for v in observations.values())
    canvas.save(out / "floor-render-ab.png")
    result = dict(source_frame=source_frame, paired_targets_sha256=pair_hash,
                  support=support, plane_shape_type=type(plane_shape).__name__,
                  physics_steps=0, observations=observations)
    (out / "floor-render-ab.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("support")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(args.package, args.capture, args.support, args.output)
