"""Author a synthetic 3D hand moving a cup between surveyed supports."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np


def ramp(samples):
    t = np.arange(samples) / samples
    return t*t*(3.-2.*t)


def emit(source_geometry, output, rear_extra_distance_m=0., rear_height_delta_m=0.):
    scene = json.loads(source_geometry.read_text())
    supports = scene["supports"]
    # Set the two measured workstations to the proved 2.60 m benchmark spacing.
    for table in supports.values():
        table["center"][1] *= 2.
    supports["table_rear"]["center"][1] -= rear_extra_distance_m
    supports["table_rear"]["center"][2] += rear_height_delta_m
    front, rear = [np.asarray(supports[k]["center"], float)
                   for k in ("table_front", "table_rear")]
    # Human task coordinates. The cup radius is 33 mm, its centre above the tabletop is 70 mm.
    pick = front + [0., -.10, .07]
    place = rear + [0., .10, .07]
    held = pick + [0., 0., .005]
    yaw = np.pi / 2
    advance = np.linspace(0., 1., 140)
    advance = advance**3 * (10.+advance*(-15.+6.*advance))
    turns = yaw + np.pi*advance
    walk = np.linspace(0., 1., 164)
    walk = walk**3 * (10.+walk*(-15.+6.*walk))
    orientations = np.r_[np.full(42, yaw), turns, np.full(164+50+35, yaw+np.pi)]
    front_axis = np.column_stack((np.cos(orientations), np.sin(orientations), np.zeros(len(orientations))))
    across = np.column_stack((-np.sin(orientations), np.cos(orientations), np.zeros(len(orientations))))
    pinch = np.broadcast_to(held, (len(orientations), 3)).copy()
    pinch[:14] += (1-ramp(14))[:, None]*[0., -.17, .065]
    pinch[28:42, 2] += .205*ramp(14)

    # Describe the human carrying the cup at a fixed radius around a turn, then walking to the rear table.
    reach = .65
    pivot = pick[:2] - [0., reach]
    turn_end = 42+len(turns)
    walk_end = turn_end+len(walk)
    pinch[42:turn_end, :2] = pivot + reach*front_axis[42:turn_end,:2]
    pinch[turn_end:walk_end, :2] = (pivot + reach*front_axis[turn_end,:2]
                                   + walk[:,None]*(place[:2]-pivot-reach*front_axis[turn_end,:2]))
    pinch[42:walk_end, 2] = pinch[41,2]
    pinch[walk_end:, :2] = place[:2]
    pinch[walk_end:walk_end+18, 2] = 1.+(place[2]-.002-1.)*ramp(18)
    pinch[walk_end+18:, 2] = place[2]-.002
    pinch[walk_end+36:walk_end+50] += ramp(14)[:,None]*[0.,.16,.122]
    pinch[walk_end+50:] = pinch[walk_end+49]

    aperture = np.full(len(pinch), .051)
    aperture[:14] = .10
    aperture[14:22] = .10-(.10-.051)*ramp(8)
    aperture[walk_end+24:walk_end+36] = .051+(.10-.051)*ramp(12)
    aperture[walk_end+36:] = .10
    wrist = pinch - .10*front_axis
    raw_phase = np.repeat(["close", "hold", "lift", "turn", "lower", "support", "open", "withdraw"],
                          [22,6,14,len(turns)+len(walk),18,6,12,14+35])
    object_xyz = pinch.copy()
    object_xyz[:27] = pick
    object_xyz[walk_end+24:] = place
    objects = np.broadcast_to(np.eye(4), (len(pinch), 4, 4)).copy()
    objects[:, :3, 3] = object_xyz
    objects[:, :3, 0] = front_axis
    objects[:, :3, 1] = across

    output.mkdir(parents=True)
    np.savez_compressed(output / "hand_landmarks.npz",
        wrist=wrist, middle_mcp=wrist+.065*front_axis,
        thumb_mcp=wrist+.035*front_axis+.025*across,
        thumb_tip=pinch+.5*aperture[:,None]*across, index_tip=pinch-.5*aperture[:,None]*across,
        hand_side="right", frame="world_xyz_m", source="synthetic_hand_from_cup_and_support_geometry",
        phase=raw_phase, video_fps=20., T_world_object=objects)
    for item in scene["objects"].values():
        for key in ("mesh", "collision_mesh", "texture"):
            path = item[key]
            shutil.copy2(source_geometry.parent / path, output / path)
    (output/"geometry.json").write_text(json.dumps(scene, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_geometry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rear-extra-distance-m", type=float, default=0.)
    parser.add_argument("--rear-height-delta-m", type=float, default=0.)
    args = parser.parse_args()
    if not np.isfinite([args.rear_extra_distance_m, args.rear_height_delta_m]).all():
        parser.error("table offsets must be finite")
    emit(args.source_geometry, args.output, args.rear_extra_distance_m, args.rear_height_delta_m)
