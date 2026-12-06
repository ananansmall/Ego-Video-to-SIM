"""Render frozen and candidate head views at each release row, without stepping physics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import sapien.core as sapien

from audit_head_visibility import build_head_scene
from check_release_view_ik import screen


def inspect(episode, package, destination, preserve_wrists=False, lead_seconds=0.):
    pair_hash = hashlib.sha256((package / "paired_targets.npz").read_bytes()).hexdigest()
    with h5py.File(episode) as h:
        if pair_hash != h.attrs["pair_sha256"]:
            raise ValueError("episode and scene pair differ")
        names = h["state/joint_names"].asstr()[:].tolist()
        states = h["state/q_actual"][:]
        times = h["timeline/sim_time_s"][:]
        frames = h["timeline/execution_frame"][:]
        poses = h["object/T_world_object"][:]
    with np.load(package / "paired_targets.npz") as pair:
        object_id = str(pair["object_ids"][0])
    scene, robot, obj, head = build_head_scene(
        package, json.loads((package / "geometry.json").read_text()), object_id, poses[0])
    if names != [joint.get_name() for joint in robot.get_active_joints()]:
        raise ValueError("rendering and recorded robot joint order differ")
    solutions = screen(episode, preserve_wrists, lead_seconds)
    selected = np.array([s["row"] for s in solutions])
    panels, records = [], []
    for row, solution in zip(selected, solutions, strict=True):
        if solution["frame"] != frames[row]:
            raise ValueError("IK and episode row mismatch")
        measured = states[row]
        candidate = measured.copy()
        for name, change in solution["joint_delta_deg"].items():
            candidate[names.index(name)] += np.deg2rad(change)
        obj.set_pose(sapien.Pose(poses[row]))
        panel = Image.new("RGB", (960, 302), "#17222a")
        draw = ImageDraw.Draw(panel)
        pixels = []
        for column, (label, q) in enumerate((("A | measured", measured), ("IK | kinematic preview", candidate))):
            robot.set_root_pose(sapien.Pose())
            robot.set_qpos(q)
            scene.update_render()
            head.take_picture()
            rgb = np.uint8(np.clip(head.get_picture("Color")[:, :, :3] * 255, 0, 255))
            mask = head.get_picture("Segmentation")[:, :, 1] == obj.per_scene_id
            count = int(np.count_nonzero(mask))
            outline = np.asarray(Image.fromarray(mask.astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 0
            rgb[outline & ~mask] = (255, 45, 175)
            pixels.append(count)
            panel.paste(Image.fromarray(rgb), (480 * column, 32))
            draw.text((480 * column + 7, 8), f"{label}  |  replay {row}  |  bottle {count} pixels", fill="white")
        panels.append(panel)
        records.append(dict(row=int(row), authorized=solution["authorized"], sim_time_s=float(times[row]), measured_pixels=pixels[0],
                            candidate_pixels=pixels[1], left_wrist_mm=solution["wrist_mm"][0],
                            right_wrist_mm=solution["wrist_mm"][1], left_wrist_deg=solution["wrist_deg"][0],
                            right_wrist_deg=solution["wrist_deg"][1], max_pose_change_deg=solution["max_change_deg"],
                            minimum_move_s=solution["minimum_move_s"], available_s=solution["available_s"],
                            candidate_center_in_image=solution["candidate_visible"]))
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "head_screen.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    # Split visits so looping media never imply a continuous station transition.
    for window in np.split(np.arange(len(selected)), np.where(np.diff(selected) != 1)[0] + 1):
        images = [panels[i] for i in window]
        images[0].save(destination / f"head_rows_{selected[window[0]]}_{selected[window[-1]]}.gif",
                       save_all=True, append_images=images[1:], duration=200, loop=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for argument in ("episode", "package", "destination"):
        p.add_argument(argument, type=Path)
    p.add_argument("--preserve-wrists", action="store_true")
    p.add_argument("--lead-seconds", type=float, default=0.)
    a = p.parse_args()
    inspect(a.episode, a.package, a.destination, a.preserve_wrists, a.lead_seconds)
