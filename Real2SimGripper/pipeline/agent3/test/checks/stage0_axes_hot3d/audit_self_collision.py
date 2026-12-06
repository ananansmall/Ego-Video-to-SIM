#!/usr/bin/env python3
"""Sample R1 self-collision and optional support clearance from recorded poses.

Uses SAPIEN CPU PhysX signed contact separation on URDF collision shapes. A
temporary large contact offset exposes pairwise proximity while leaving
collision geometry and rest offsets unchanged. SRDF-disabled pairs are filtered.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("repo", type=Path)
ap.add_argument("poses", type=Path, help="NPZ with q/base and frames or time_s")
ap.add_argument("out", type=Path)
ap.add_argument("--package", type=Path, help="geometry package for table/stool clearance")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

def repo_relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(a.repo.resolve()).as_posix()
    except ValueError:
        return path.as_posix()

os.environ.setdefault("OMP_NUM_THREADS", "1")
s = runpy.run_path(str(a.repo / "pipeline/agent3/stage0/stage0_render.py"))
scene, robot = s["_build_scene"]()
z = dict(np.load(a.poses, allow_pickle=False))
q = np.asarray(z["q"], dtype=float)
base = np.asarray(z["base"], dtype=float)
n = len(q)
assert n > 0 and q.shape == (n, robot.dof) and base.shape == (n, 3)
assert np.isfinite(q).all() and np.isfinite(base).all()
has_source_frames = "frames" in z
if has_source_frames:
    frames = np.asarray(z["frames"])
    assert frames.ndim == 1 and len(frames) == n and frames.dtype.kind in "iu"
    frames = frames.astype(int)
    assert np.all(np.diff(frames) > 0)
else:
    frames = None
has_time = "time_s" in z
times = np.asarray(z["time_s"], dtype=float) if has_time else np.full(n, np.nan)
if has_time:
    assert times.shape == (n,) and np.isfinite(times).all() and np.all(np.diff(times) > 0)
joints = robot.get_active_joints()
joint_names = np.asarray([joint.get_name() for joint in joints])
assert np.array_equal(z["joint_names"], joint_names), (z["joint_names"], joint_names)

support_names = []
if a.package:
    geometry = a.package / "geometry.json"
    _, support_specs = s["build_world"](
        scene, SimpleNamespace(geometry=geometry, support_names=None, scene_asset_dir=None), None, None)
    support_names = list(support_specs)
    support_entities = {entity.name: entity for entity in scene.entities if entity.name in support_names}
    support_shapes = {
        name: [shape for component in support_entities[name].components
               for shape in getattr(component, "get_collision_shapes", lambda: [])()]
        for name in support_names if name in support_entities
    }
    if set(support_shapes) != set(support_names) or any(not shapes for shapes in support_shapes.values()):
        raise ValueError("Support clearance requires collision shapes for every named support")
else:
    support_specs, support_shapes = {}, {}

srdf = Path(os.environ["R1_ASSET_DIR"]) / "robot.srdf"
disabled = {}
for node in ET.parse(srdf).getroot().findall("disable_collisions"):
    pair = tuple(sorted((node.attrib["link1"], node.attrib["link2"])))
    disabled[pair] = node.attrib.get("reason", "")
links = {link.get_name(): link for link in robot.get_links()}
collision_links = sorted(name for name, link in links.items() if link.get_collision_shapes())
all_pairs = list(itertools.combinations(collision_links, 2))
pairs = [pair for pair in all_pairs if pair not in disabled]
pair_set = set(pairs)
shape_count = sum(len(links[name].get_collision_shapes()) for name in collision_links)
QUERY_OFFSET_M = 2.0
SUPPORT_QUERY_OFFSET_M = 5.0
scene.set_timestep(1e-4)
default_offsets = [float(shape.get_contact_offset()) for name in collision_links
                   for shape in links[name].get_collision_shapes()]
for name in collision_links:
    for shape in links[name].get_collision_shapes():
        shape.set_contact_offset(QUERY_OFFSET_M)
for shapes in support_shapes.values():
    for shape in shapes:
        shape.set_contact_offset(SUPPORT_QUERY_OFFSET_M)
support_pairs = [(link, support) for support in support_names for link in collision_links]
support_pair_set = set(support_pairs)
expected = len(pairs)

def arm_side(name):
    if name.startswith(("left_arm_", "left_gripper_", "left_realsense_")):
        return "left"
    if name.startswith(("right_arm_", "right_gripper_", "right_realsense_")):
        return "right"
    return ""

def pair_group(pair):
    sides = tuple(arm_side(name) for name in pair)
    if sides == ("left", "right") or sides == ("right", "left"):
        return "arm_arm"
    if sides[0] and sides[0] == sides[1]:
        return "within_left_arm" if sides[0] == "left" else "within_right_arm"
    if sides[0] or sides[1]:
        return "arm_to_body"
    return "body_to_body"

groups = ("arm_arm", "within_left_arm", "within_right_arm", "arm_to_body", "body_to_body")
group_pairs = {group: [pair for pair in pairs if pair_group(pair) == group] for group in groups}
pair_csv = a.out / "collision_pairs.csv"
frame_csv = a.out / "collision_frames.csv"
frame_rows = []
collision_records = []
with pair_csv.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=[
        "row_index", "source_frame", "time_s", "link_a", "link_b", "pair_group", "detected",
        "signed_separation_mm", "penetration_mm", "clearance_mm"])
    writer.writeheader()
    for index in range(n):
        robot.set_root_pose(s["base_pose"](*base[index]))
        robot.set_qpos(q[index])
        robot.set_qvel(np.zeros(robot.dof))
        scene.step()
        probe_joint_delta_deg = float(np.degrees(np.max(np.abs(robot.get_qpos() - q[index]))))
        observed, support_observed = {}, {}
        for contact in scene.get_contacts():
            names = tuple(sorted(body.get_entity().get_name() for body in contact.bodies))
            if len(names) != 2 or not contact.points:
                continue
            separation = min(float(point.separation) for point in contact.points)
            if names in pair_set:
                observed[names] = min(observed.get(names, float("inf")), separation)
            if names[0] in links and names[1] in support_names:
                support_observed[(names[0], names[1])] = min(
                    support_observed.get((names[0], names[1]), float("inf")), separation)
            elif names[1] in links and names[0] in support_names:
                support_observed[(names[1], names[0])] = min(
                    support_observed.get((names[1], names[0]), float("inf")), separation)
        detected = len(observed)
        row = {
            "row_index": index,
            "source_frame": int(frames[index]) if has_source_frames else "",
            "time_s": float(times[index]) if has_time else "",
            "q_sha256": hashlib.sha256(q[index].tobytes()).hexdigest(),
            "base_x_m": float(base[index, 0]), "base_y_m": float(base[index, 1]),
            "base_yaw_rad": float(base[index, 2]), "max_probe_joint_delta_deg": probe_joint_delta_deg,
            "pairs_expected": expected, "pairs_detected": detected, "pair_coverage": detected / expected,
            "query_contact_offset_per_shape_mm": QUERY_OFFSET_M * 1000,
        }
        worst = min(observed.items(), key=lambda item: item[1]) if observed else (("", ""), float("nan"))
        row.update(
            full_robot_worst_pair="::".join(worst[0]) if worst[0] else "",
            full_robot_min_signed_separation_mm=worst[1] * 1000 if observed else "",
            full_robot_penetration_mm=max(0., -worst[1] * 1000) if observed else "",
            full_robot_clearance_mm=max(0., worst[1] * 1000) if observed else "")
        for group, members in group_pairs.items():
            found = [(pair, observed[pair]) for pair in members if pair in observed]
            min_pair, min_sep = min(found, key=lambda item: item[1]) if found else (("", ""), float("nan"))
            hits = [(pair, sep) for pair, sep in found if sep < -1e-6]
            row[f"{group}_pairs_expected"] = len(members)
            row[f"{group}_pairs_detected"] = len(found)
            row[f"{group}_collisions"] = len(hits)
            row[f"{group}_worst_pair"] = "::".join(min_pair) if min_pair[0] else ""
            row[f"{group}_min_signed_separation_mm"] = min_sep * 1000 if found else ""
            row[f"{group}_penetration_mm"] = max(0., -min_sep * 1000) if found else ""
            row[f"{group}_clearance_mm"] = max(0., min_sep * 1000) if found else ""
            if hits:
                collision_records.extend({"row_index": index,
                                          "source_frame": int(frames[index]) if has_source_frames else None,
                                          "time_s": float(times[index]) if has_time else None,
                                          "link_a": pair[0], "link_b": pair[1],
                                          "pair_group": group, "penetration_mm": -sep * 1000}
                                         for pair, sep in hits)
        for support in support_names:
            members = [(link, support) for link in collision_links]
            found = [(pair, support_observed[pair]) for pair in members if pair in support_observed]
            min_pair, min_sep = min(found, key=lambda item: item[1]) if found else (("", support), float("nan"))
            hits = [(pair, sep) for pair, sep in found if sep < -1e-6]
            prefix = f"support_{support}"
            row[f"{prefix}_pairs_expected"] = len(members)
            row[f"{prefix}_pairs_detected"] = len(found)
            row[f"{prefix}_collisions"] = len(hits)
            row[f"{prefix}_closest_link"] = min_pair[0]
            row[f"{prefix}_min_signed_separation_mm"] = min_sep * 1000 if found else ""
            row[f"{prefix}_penetration_mm"] = max(0., -min_sep * 1000) if found else ""
            row[f"{prefix}_clearance_mm"] = max(0., min_sep * 1000) if found else ""
            if hits:
                collision_records.extend({"row_index": index,
                                          "source_frame": int(frames[index]) if has_source_frames else None,
                                          "time_s": float(times[index]) if has_time else None,
                                          "link_a": pair[0], "link_b": pair[1],
                                          "pair_group": prefix, "penetration_mm": -sep * 1000}
                                         for pair, sep in hits)
        frame_rows.append(row)
        for pair in pairs:
            sep = observed.get(pair)
            writer.writerow({
                "row_index": index, "source_frame": int(frames[index]) if has_source_frames else "",
                "time_s": float(times[index]) if has_time else "", "link_a": pair[0], "link_b": pair[1],
                "pair_group": pair_group(pair), "detected": sep is not None,
                "signed_separation_mm": "" if sep is None else sep * 1000,
                "penetration_mm": "" if sep is None else max(0., -sep * 1000),
                "clearance_mm": "" if sep is None else max(0., sep * 1000),
            })
        for pair in support_pairs:
            sep = support_observed.get(pair)
            writer.writerow({
                "row_index": index, "source_frame": int(frames[index]) if has_source_frames else "",
                "time_s": float(times[index]) if has_time else "", "link_a": pair[0], "link_b": pair[1],
                "pair_group": f"support_{pair[1]}", "detected": sep is not None,
                "signed_separation_mm": "" if sep is None else sep * 1000,
                "penetration_mm": "" if sep is None else max(0., -sep * 1000),
                "clearance_mm": "" if sep is None else max(0., sep * 1000),
            })

fieldnames = list(frame_rows[0])
with frame_csv.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(frame_rows)

# Independent known closed-finger posture verifies the sign and offset invariance.
probe_q = q[0].copy()
probe_joint_indices = {joint.get_name(): index for index, joint in enumerate(joints)}
for side in ("left", "right"):
    for finger in (1, 2):
        index = probe_joint_indices[f"{side}_gripper_finger_joint{finger}"]
        probe_q[index] = joints[index].get_limits()[0][0]

def offset_probe(offset=None):
    probe_scene, probe_robot = s["_build_scene"]()
    probe_scene.set_timestep(1e-4)
    if offset is not None:
        for link in probe_robot.get_links():
            for shape in link.get_collision_shapes():
                shape.set_contact_offset(offset)
    probe_robot.set_root_pose(s["base_pose"](*base[0]))
    probe_robot.set_qpos(probe_q)
    probe_robot.set_qvel(np.zeros(probe_robot.dof))
    probe_scene.step()
    q_after = probe_robot.get_qpos().copy()
    observed = {}
    for contact in probe_scene.get_contacts():
        names = tuple(sorted(body.get_entity().get_name() for body in contact.bodies))
        if names in (("left_gripper_finger_link1", "left_gripper_finger_link2"),
                     ("right_gripper_finger_link1", "right_gripper_finger_link2")):
            observed["::".join(names)] = min(float(point.separation) for point in contact.points)
    return q_after, observed

q_default, overlaps_default = offset_probe()
q_large, overlaps_large = offset_probe(QUERY_OFFSET_M)
known_overlap = "left_gripper_finger_link1::left_gripper_finger_link2"
assert known_overlap in overlaps_default and overlaps_default[known_overlap] < 0.
assert known_overlap in overlaps_large and overlaps_large[known_overlap] < 0.
assert np.isclose(overlaps_default[known_overlap], overlaps_large[known_overlap], atol=1e-7)
q_offset_unchanged = np.allclose(q_default, q_large, atol=1e-7)

def closest_approach(group_names, key_prefix=None):
    candidates = []
    for row in frame_rows:
        for group in group_names:
            sep_key = f"{group}_min_signed_separation_mm" if key_prefix is None else f"{key_prefix}{group}_min_signed_separation_mm"
            if row.get(sep_key, "") != "":
                pair_key = f"{group}_worst_pair" if key_prefix is None else f"{key_prefix}{group}_closest_link"
                candidates.append({"row_index": row["row_index"], "source_frame": row["source_frame"],
                                   "time_s": row["time_s"], "pair": row.get(pair_key, ""),
                                   "signed_separation_mm": row[sep_key]})
    return min(candidates, key=lambda item: item["signed_separation_mm"], default=None)

summary = {
    "input_poses": repo_relative(a.poses),
    "input_poses_sha256": hashlib.sha256(a.poses.read_bytes()).hexdigest(),
    "reproduction_command": (
        "source pipeline/portable_env.sh && "
        "$HOME/miniconda3/envs/robotwin_curobo/bin/python "
        "pipeline/agent3/test/checks/stage0_axes_hot3d/audit_self_collision.py "
        f". {repo_relative(a.poses)} {repo_relative(a.out)}" +
        (f" --package {repo_relative(a.package)}" if a.package else "")),
    "row_count": n,
    "source_frame_ids": frames.tolist() if has_source_frames else None,
    "time_s_range": [float(times[0]), float(times[-1])] if has_time else None,
    "query": "SAPIEN CPU PhysX signed contact separation on URDF collision shapes",
    "urdf": "$R1_ASSET_DIR/robot.urdf",
    "urdf_sha256": hashlib.sha256((Path(os.environ["R1_ASSET_DIR"]) / "robot.urdf").read_bytes()).hexdigest(),
    "srdf": "$R1_ASSET_DIR/robot.srdf", "srdf_sha256": hashlib.sha256(srdf.read_bytes()).hexdigest(),
    "collision_links": collision_links, "collision_link_count": len(collision_links),
    "collision_shape_count": shape_count, "all_urdf_shape_pairs": len(all_pairs),
    "srdf_disabled_pairs_filtered": len(set(all_pairs) & set(disabled)),
    "srdf_disabled_pair_reasons": {reason: sum(value == reason for value in disabled.values())
                                    for reason in sorted(set(disabled.values()))},
    "monitored_pairs_after_srdf": expected,
    "monitored_pair_groups": {name: len(value) for name, value in group_pairs.items()},
    "contact_offset_per_shape_mm": QUERY_OFFSET_M * 1000,
    "pair_detection_coverage": {
        "min": float(min(row["pair_coverage"] for row in frame_rows)),
        "mean": float(np.mean([row["pair_coverage"] for row in frame_rows])),
        "all_pairs_detected_every_row": all(row["pairs_detected"] == expected for row in frame_rows),
    },
    "srdf_filter_applied": True,
    "fingers_included": any(name.startswith(("left_gripper_finger_", "right_gripper_finger_"))
                             for name in collision_links),
    "arm_arm": {
        "collision_pair_hits": sum(row["arm_arm_collisions"] for row in frame_rows),
        "collision_rows": sum(bool(row["arm_arm_collisions"]) for row in frame_rows),
        "first_collision": next(({"row_index": row["row_index"], "source_frame": row["source_frame"],
                                  "time_s": row["time_s"], "pair": row["arm_arm_worst_pair"],
                                  "penetration_mm": row["arm_arm_penetration_mm"]}
                                 for row in frame_rows if row["arm_arm_collisions"]), None),
        "deepest_collision": max((row for row in collision_records if row["pair_group"] == "arm_arm"),
                                 key=lambda row: row["penetration_mm"], default=None),
        "closest_approach": closest_approach(("arm_arm",)),
    },
    "other_self": {
        "collision_pair_hits": sum(row[f"{group}_collisions"] for row in frame_rows for group in
                                    ("within_left_arm", "within_right_arm", "arm_to_body", "body_to_body")),
        "collision_rows": sum(any(row[f"{group}_collisions"] for group in
                                  ("within_left_arm", "within_right_arm", "arm_to_body", "body_to_body"))
                              for row in frame_rows),
        "closest_approach": closest_approach(("within_left_arm", "within_right_arm",
                                               "arm_to_body", "body_to_body")),
    },
    "max_probe_joint_delta_deg": max(row["max_probe_joint_delta_deg"] for row in frame_rows),
    "known_overlap_offset_validation": {
        "pair": known_overlap,
        "known_closed_finger_q_rad": {name: float(probe_q[index]) for name, index in probe_joint_indices.items()
                                      if "gripper_finger_joint" in name},
        "small_default_contact_offset_per_shape_mm": {
            "min": min(default_offsets) * 1000, "max": max(default_offsets) * 1000},
        "default_signed_separation_mm": overlaps_default[known_overlap] * 1000,
        "expanded_signed_separation_mm": overlaps_large[known_overlap] * 1000,
        "q_after_step_unchanged_by_offset_expansion": q_offset_unchanged,
    },
    "temporal_scope": "sampled rows only; no continuous swept-volume claim",
    "full_robot_closest_approach": closest_approach(
        ("arm_arm", "within_left_arm", "within_right_arm", "arm_to_body", "body_to_body")),
}
if a.package:
    summary["support_clearance"] = {
        "package": repo_relative(a.package),
        "geometry_sha256": hashlib.sha256((a.package / "geometry.json").read_bytes()).hexdigest(),
        "support_names": support_names,
        "supported_pair_count": len(support_pairs),
        "contact_offset_per_support_shape_mm": SUPPORT_QUERY_OFFSET_M * 1000,
        "pair_detection_coverage": {
            support: {
                "min": min(row[f"support_{support}_pairs_detected"] /
                           row[f"support_{support}_pairs_expected"] for row in frame_rows),
                "all_robot_links_detected_every_row": all(
                    row[f"support_{support}_pairs_detected"] == row[f"support_{support}_pairs_expected"]
                    for row in frame_rows),
            } for support in support_names
        },
        "by_support": {
            support: {
                "collision_rows": sum(bool(row[f"support_{support}_collisions"]) for row in frame_rows),
                "first_collision": next(({"row_index": row["row_index"], "source_frame": row["source_frame"],
                                          "time_s": row["time_s"],
                                          "link": row[f"support_{support}_closest_link"],
                                          "penetration_mm": row[f"support_{support}_penetration_mm"]}
                                         for row in frame_rows if row[f"support_{support}_collisions"]), None),
                "closest_approach": min(
                    ({"row_index": row["row_index"], "source_frame": row["source_frame"],
                      "time_s": row["time_s"], "link": row[f"support_{support}_closest_link"],
                      "signed_separation_mm": row[f"support_{support}_min_signed_separation_mm"]}
                     for row in frame_rows if row[f"support_{support}_min_signed_separation_mm"] != ""),
                    key=lambda item: item["signed_separation_mm"], default=None),
            } for support in support_names
        }
    }
summary["outputs"] = {"frame_csv": repo_relative(frame_csv), "pair_csv": repo_relative(pair_csv)}
summary["sha256"] = {"frame_csv": hashlib.sha256(frame_csv.read_bytes()).hexdigest(),
                     "pair_csv": hashlib.sha256(pair_csv.read_bytes()).hexdigest()}
(a.out / "collision_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({
    "rows": n,
    "source_frames": [int(frames[0]), int(frames[-1])] if has_source_frames else None,
    "time_s_range": [float(times[0]), float(times[-1])] if has_time else None,
    "links": len(collision_links), "collision_shapes": shape_count,
    "pairs_expected": expected, "pair_coverage": summary["pair_detection_coverage"],
    "arm_arm_collision_rows": summary["arm_arm"]["collision_rows"],
    "arm_arm_first_collision": summary["arm_arm"]["first_collision"],
    "other_self_collision_rows": summary["other_self"]["collision_rows"],
    "support_clearance": summary.get("support_clearance"),
    "offset_q_unchanged": q_offset_unchanged,
    "frame_csv": str(frame_csv), "pair_csv": str(pair_csv),
}, indent=2))
