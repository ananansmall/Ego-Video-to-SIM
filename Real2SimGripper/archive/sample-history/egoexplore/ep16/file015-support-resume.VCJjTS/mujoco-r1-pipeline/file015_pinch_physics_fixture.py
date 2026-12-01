"""Exercise the measured R1 finger boxes against the bottle under gravity."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import sapien.core as sapien
import trimesh

from file015_object_pinch_probe import finger_geometry


DT = 1 / 250


def pose(T):
    return sapien.Pose(T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]])


def component(actor):
    return next(c for c in actor.get_components() if hasattr(c, "get_linear_velocity"))


def build_box(scene, name, mode, half, mat, color=None):
    b = scene.create_actor_builder()
    b.set_physx_body_type(mode)
    b.add_box_collision(half_size=half, material=mat)
    if color is not None:
        visual = sapien.render.RenderMaterial(base_color=[*color, 1.], roughness=.72)
        b.add_box_visual(half_size=half, material=visual)
    return b.build(name=name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("urdf", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pad-forward", type=float, required=True)
    p.add_argument("--mass-kg", type=float, default=.08)
    p.add_argument("--render", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with np.load(a.geometry, allow_pickle=False) as d:
        reference = d["world_object"][0].copy()
        T_object_pad = d["object_pad"]
        q_contact = d["grip"][0]
    aligned = a.result / "aligned"
    meta = json.loads((aligned / "object_assets.json").read_text())
    visual_mesh = aligned / meta["variants"]["display"]["mesh"]
    mesh = trimesh.load(visual_mesh, force="mesh", process=False)
    mesh = mesh.convex_hull
    bottle_axis = int(np.argmax(mesh.extents))
    mesh.export(a.out / "bottle_collision_hull.obj")
    finger_specs = finger_geometry(a.urdf, a.pad_forward)
    reference[:3, 3] = [0., 0., .0006 - (mesh.vertices @ reference[:3, :3].T)[:, 2].min()]
    grasp_pose = reference @ T_object_pad
    scene = sapien.Scene()
    scene.set_timestep(DT)
    mat = scene.create_physical_material(.5, .5, 0.)
    bench = build_box(scene, "fixture_bench", "static", [.3,.3,.0225], mat,
                      [.45,.5,.56] if a.render else None)
    bench.set_pose(sapien.Pose([0, 0, -.0225]))
    b = scene.create_actor_builder()
    b.add_convex_collision_from_file(str(a.out / "bottle_collision_hull.obj"), material=mat)
    if a.render:
        b.add_visual_from_file(str(visual_mesh))
    bottle = b.build(name="bottle")
    bottle.set_pose(pose(reference))
    component(bottle).mass = a.mass_kg
    colors = [[.11,.37,.70], [.22,.58,.36]]
    fingers = [build_box(scene, f"pad_{i}", "kinematic", f["half"], mat, colors[i] if a.render else None)
               for i, f in enumerate(finger_specs)]
    if a.render:
        import cv2
        import imageio.v2 as imageio
        scene.set_ambient_light([.85, .85, .85])
        scene.add_directional_light([.3, .2, -1.], [.55, .55, .55])
        camera = scene.add_camera("fixture_camera", 768, 480, np.deg2rad(50), .01, 10)
        eye = np.array([.30, -.48, .31])
        front = np.array([.055, 0., .10]) - eye
        front /= np.linalg.norm(front)
        left = np.cross([0, 0, 1], front)
        left /= np.linalg.norm(left)
        camera_T = np.eye(4)
        camera_T[:3, :3] = np.column_stack([front, left, np.cross(front, left)])
        camera_T[:3, 3] = eye
        camera.entity.set_pose(pose(camera_T))
        video = imageio.get_writer(a.out / "fixture_transport.mp4", fps=30, codec="libx264")
        samples = []

    def finger_poses(pad, q):
        for finger, f, value in zip(fingers, finger_specs, q):
            xyz = f["box"] + value * f["move"]
            matrix = pad.copy()
            matrix[:3, 3] += pad[:3, :3] @ xyz
            yield finger, pose(matrix)

    q_open = np.array([f["upper"] for f in finger_specs])
    q_hold = np.maximum(q_contact - .0006, 0.)
    for finger, location in finger_poses(grasp_pose, q_open):
        finger.set_pose(location)
    records = []
    initial_before_lift = None
    for step in range(480):
        close = np.clip((step - 40)/80, 0., 1.)
        q = q_open*(1-close) + q_hold*close
        dz = .065*np.clip((step-170)/90, 0., 1.)
        dx = .12*np.clip((step-260)/140, 0., 1.)
        pad = grasp_pose.copy()
        pad[:3, 3] += [dx, 0., dz]
        for finger, location in finger_poses(pad, q):
            component(finger).set_kinematic_target(location)
        scene.step()
        obj = bottle.get_pose().to_transformation_matrix()
        relative = np.linalg.solve(pad, obj)
        if step == 169:
            initial_before_lift = relative
        rotation_shift = tilt = 0.
        if initial_before_lift is not None:
            rotation_shift = float(np.degrees(Rotation.from_matrix(
                initial_before_lift[:3,:3].T @ relative[:3,:3]).magnitude()))
            u = initial_before_lift[:3, bottle_axis].astype(np.float64)
            v = relative[:3, bottle_axis].astype(np.float64)
            tilt = float(np.degrees(np.arccos(np.clip((u@v)/(np.linalg.norm(u)*np.linalg.norm(v)), -1, 1))))
        touched = set()
        for c in scene.get_contacts():
            names = {b.get_entity().get_name() for b in c.bodies}
            if "bottle" in names and any(float(np.linalg.norm(pt.impulse)) > 1e-8 for pt in c.points):
                touched.update(names - {"bottle"})
        records.append(dict(step=step, phase=("close" if step<170 else "lift" if step<260 else "carry"),
                            bottle_center_m=obj[:3, 3].tolist(),
                            bilateral_impulse=bool({"pad_0", "pad_1"} <= touched),
                            bench_contact="fixture_bench" in touched,
                            relative_rotation_deg=rotation_shift, bottle_axis_tilt_deg=tilt,
                            relative_shift_m=float(np.linalg.norm(relative[:3, 3] - initial_before_lift[:3,3]))
                            if initial_before_lift is not None else 0.))
        if a.render and (step % 8 == 0 or step in (168, 264, 448)):
            scene.update_render()
            camera.take_picture()
            rgb = np.uint8(255*np.clip(camera.get_picture("Color")[:,:,:3], 0, 1))
            phase = records[-1]["phase"]
            cv2.rectangle(rgb, (0,0), (768,36), (28,30,34), -1)
            cv2.putText(rgb, f"Isolated R1 pad geometry | {phase.upper()} | t={step*DT:.2f}s",
                        (13,24), cv2.FONT_HERSHEY_SIMPLEX, .59, (240,240,245), 1, cv2.LINE_AA)
            video.append_data(rgb)
            if step in (0,168,264,448):
                samples.append(rgb)
    if a.render:
        video.close()
        panel = np.vstack([np.hstack(samples[:2]), np.hstack(samples[2:])])
        cv2.imwrite(str(a.out / "fixture_transport.jpg"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    active = records[180:440]
    tail = records[-1]
    peak_rotation = max(records[169:], key=lambda r: r["relative_rotation_deg"])
    report = dict(scope="actual R1 collision boxes driven kinematically on a diagnostic bench, native bottle mesh convex hull; no whole-body dynamics or rack support",
                  mass_kg=a.mass_kg, timestep_s=DT, commanded_translation_m=.12, commanded_lift_m=.065,
                  bilateral_steps_after_lift_begins=sum(r["bilateral_impulse"] for r in active),
                  tested_steps_after_lift_begins=len(active),
                  last_bench_contact=tail["bench_contact"],
                  actual_final_motion_m=(np.array(tail["bottle_center_m"])-records[169]["bottle_center_m"]).tolist(),
                  max_relative_rotation_deg=peak_rotation["relative_rotation_deg"],
                  max_rotation_step=peak_rotation["step"],
                  maximum_bottle_axis_tilt_deg=max(r["bottle_axis_tilt_deg"] for r in records[169:]),
                  maximum_rel_translation_mm=max(r["relative_shift_m"] for r in records[169:])*1000)
    report["retained_in_fixture"] = bool(not report["last_bench_contact"] and
                                         report["maximum_rel_translation_mm"] <= 5 and
                                         report["bilateral_steps_after_lift_begins"] >= len(active)*.9)
    (a.out / "trace.json").write_text(json.dumps(records, indent=2)+"\n")
    (a.out / "result.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
