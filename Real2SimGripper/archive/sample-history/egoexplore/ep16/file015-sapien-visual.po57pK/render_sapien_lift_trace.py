"""Render a recorded full-R1 SAPIEN lift without resimulating it."""
import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import sapien.core as sapien
import trimesh

from stage0_render import _build_scene, add_bottle, base_pose, camera, pose, rg, tile_label


def picture(view):
    view.take_picture()
    return np.uint8(255 * np.clip(view.get_picture("Color")[:, :, :3], 0, 1))


def line(image, text, y):
    cv2.putText(image, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, .55,
                (245, 245, 245), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = json.loads((args.run / "lift_result.json").read_text())
    records = json.loads((args.run / "lift_trace.json").read_text())
    with np.load(args.run.parent / "D_geometry_contact_target.npz", allow_pickle=False) as reference:
        i = np.flatnonzero(reference["src_frames"] == result["source_frame"]).item()
        initial_object = reference["T_world_object"][i]
        pad = reference["T_world_pad"][i]
        base = reference["base_se2"][i]
    hull = trimesh.load(args.run.parent / "bottle_collision_hull.obj", force="mesh", process=False)
    v = hull.vertices @ initial_object[:3, :3].T + initial_object[:3, 3]
    lo, hi = v.min(axis=0), v.max(axis=0)
    half_size = [*np.maximum(.07, (hi[:2] - lo[:2]) / 2 + .04), .01]
    stand_center = [*((lo[:2] + hi[:2]) / 2), result["diagnostic_stand_top_world_z_m"] - .01]

    scene, robot = _build_scene()
    robot.set_root_pose(base_pose(*base))
    rg.create_box(scene, sapien.Pose(p=stand_center), half_size=half_size,
                  color=(.15, .46, .51), name="diagnostic_stand", is_static=True)
    bottle = add_bottle(scene, args.mesh)
    center = np.r_[.5 * (base[:2] + initial_object[:2, 3]), .80]
    overview = camera(scene, "whole_r1", center, center + [1.8, -1.4, .95], 640, 480)
    close_center = initial_object[:3, 3] - [0, 0, .025]
    close_offset = .38 * pad[:3, 0] + .29 * pad[:3, 1] + [0, 0, .14]
    close = camera(scene, "gripper_and_stand", close_center, close_center + close_offset, 640, 480)

    assert len(records["close"]) == result["close_steps"]
    assert len(records["lift"]) == result["lift_steps"]
    phases = [("close", step) for step in records["close"]]
    phases.extend(("lift", step) for step in records["lift"])
    samples = phases[::4]
    if samples[-1] != phases[-1]:
        samples.append(phases[-1])
    start_lift_z = np.asarray(records["close"][-1]["bottle_pose"])[2, 3]
    with imageio.get_writer(args.out, fps=25, macro_block_size=2, quality=8) as output:
        for phase, record in samples:
            T_world_object = np.asarray(record["bottle_pose"])
            q = np.asarray(record["robot_qpos"])
            assert q.shape == robot.get_qpos().shape and np.isfinite(q).all()
            assert T_world_object.shape == (4, 4) and np.isfinite(T_world_object).all()
            robot.set_qpos(q)
            bottle.set_pose(pose(T_world_object))
            scene.update_render()
            panels = [tile_label(picture(view), text) for view, text in
                      ((overview, "SAPIEN measured state / full R1"),
                       (close, "Gripper, bottle and diagnostic stand"))]
            row = np.hstack(panels)
            status = np.full((73, row.shape[1], 3), 23, np.uint8)
            line(status, f"F4326 diagnostic | {phase.upper()} | 0.4x | fixed base", 24)
            if phase == "lift":
                actual = (T_world_object[2, 3] - start_lift_z) * 1000
                line(status, f"Final planned lift: 50 mm  |  Bottle rise so far: {actual:.1f} mm", 52)
            rendered = np.vstack([row, status, status[:1]])
            output.append_data(rendered)
        for _ in range(25):
            output.append_data(rendered)


if __name__ == "__main__":
    main()
