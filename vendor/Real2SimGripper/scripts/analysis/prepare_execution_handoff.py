#!/usr/bin/env python3
"""Prepare a hash-bound R1 execution package from Stage 0 IK and Stage 1 AGILE."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from large_range_track import GRIP_INNER_A, GRIP_INNER_K, GRIP_MAX, grasp_width_for_object


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def opposed_grasp(mesh, object_pose, agile_pad, stage0_base):
    """Fit a horizontal R1 pinch to the actual object collision cross-section."""
    world = mesh.copy()
    world.apply_transform(object_pose)
    height = float(world.bounds[:, 2].mean())
    section = world.section(plane_origin=[0, 0, height], plane_normal=[0, 0, 1])
    if section is None:
        raise ValueError("Object collision mesh has no usable cross-section")
    xy = np.unique(section.vertices[:, :2], axis=0)
    hull = ConvexHull(xy)
    points = xy[hull.vertices]
    center = points.mean(axis=0)
    heading = center - stage0_base[:2]
    candidates = []
    clearance = .010   # total jaw clearance while approaching, in metres
    normals = hull.equations[:, :2]
    for normal in normals:
        if np.max(normals @ -normal) < .95:
            continue
        forward = np.array([normal[1], -normal[0]])
        if forward @ heading < 0:
            forward = -forward
        projection = points @ normal
        width = float(np.ptp(projection))
        if (width + clearance - GRIP_INNER_A) / GRIP_INNER_K > GRIP_MAX:
            continue
        for axis in (normal, -normal):
            x, y = np.r_[forward, 0.], np.r_[axis, 0.]
            orientation = np.column_stack((x, y, np.cross(x, y)))
            # Symmetric jaws permit both signs of Y. Match the full AGILE
            # orientation so a valid pinch does not introduce a wrist half-turn.
            angle = Rotation.from_matrix(agile_pad[:3, :3].T @ orientation).magnitude()
            candidates.append((float(angle), width, orientation, normal,
                               (projection.min() + projection.max()) / 2))
    if not candidates:
        raise ValueError("No opposed cross-section fits the R1 jaw envelope")
    _, width, orientation, axis, midpoint = min(candidates, key=lambda item: item[0])
    pose = np.eye(4)
    pose[:3, :3] = orientation
    pose[:2, 3] = center + axis * (midpoint - center @ axis)
    pose[2, 3] = height
    return pose, width, (width + clearance - GRIP_INNER_A) / GRIP_INNER_K


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "stage0-trace", "stage0-csv", "events", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    src = args.package.resolve()
    meta = json.loads((src / "geometry.json").read_text())
    manifest = json.loads((src / "agile_pair_manifest.json").read_text())
    trace_sha = sha(args.stage0_trace)
    pair_sha = sha(src / "paired_targets.npz")
    if trace_sha != manifest["stage0_sha256"] or pair_sha != manifest["pair_sha256"]:
        raise ValueError("Stage 0 or Stage 1 digest mismatch")
    events = json.loads(args.events.read_text())
    if events["source_video_sha256"] != manifest["source_video_sha256"]:
        raise ValueError("Release evidence references a different source clip")
    with np.load(src / "paired_targets.npz", allow_pickle=False) as baseline:
        pair = dict(baseline)
    frames = pair["src_frames"]
    with args.stage0_csv.open(newline="") as stream:
        ik = list(csv.DictReader(stream))
    if not np.array_equal(frames, [int(row["source_frame"]) for row in ik]):
        raise ValueError("Stage 0 IK is not aligned to the pair source frames")
    base_keys = [f"base_fk_{axis}" for axis in ("x_m", "y_m", "yaw_rad")]
    arm_keys = [f"{group}_joint_{j}_rad" for group, count in (("right_arm", 6), ("torso", 4))
                for j in range(1, count + 1)]
    base = np.array([[float(row[k]) for k in base_keys] for row in ik])
    arm = np.array([[float(row[k]) for k in arm_keys] for row in ik])
    if not np.isfinite(base).all() or not np.isfinite(arm).all():
        raise ValueError("Stage 0 IK contains invalid values")
    grasp, release = [int(np.flatnonzero(frames == events[key])[0])
                      for key in ("grasp_frame", "release_frame")]
    pick, seat = [next(w for w in manifest["windows"] if w["window_id"] == label)
                  for label in ("pick", "seat")]
    object_id = str(pair["object_ids"][grasp])
    for row, window in ((grasp, pick), (release, seat)):
        first, last = window["source_frames"]
        if not first < frames[row] < last or window["object_id"] != object_id:
            raise ValueError("Source event is outside its confirmed object window")
    if grasp >= release or str(pair["support_ids"][release]) not in meta["supports"]:
        raise ValueError("Release event has no destination support")
    obj = pair["T_world_object"]
    pad = pair["T_world_pad"].copy()
    grip = pair["grip"].copy()
    spec = meta["objects"][object_id]
    mesh = trimesh.load(src / spec.get("collision_mesh", spec["mesh"]), force="mesh")
    grasp_pose, width, open_width = opposed_grasp(mesh, obj[grasp], pad[grasp], base[grasp])
    close_width = grasp_width_for_object(width)
    local = np.linalg.solve(obj[grasp], grasp_pose)
    for row in np.flatnonzero(pair["contact_blend"] > 0):
        blend = float(pair["contact_blend"][row])
        target = obj[row] @ local
        increment = Rotation.from_matrix(pad[row, :3, :3].T @ target[:3, :3]).as_rotvec()
        pad[row, :3, :3] = pad[row, :3, :3] @ Rotation.from_rotvec(blend * increment).as_matrix()
        pad[row, :3, 3] += blend * (target[:3, 3] - pad[row, :3, 3])
        grip[row] += blend * (close_width - grip[row])
    pad[grasp] = grasp_pose
    grip[grasp] = close_width
    pair["T_world_pad"] = pad
    pair["grip"] = grip
    if "T_pad_object" in pair:
        active = pair["contact_blend"] > 0
        pair["T_pad_object"][active] = np.linalg.solve(pad[active], obj[active])
    args.out.mkdir(parents=True)
    for asset in src.iterdir():
        if asset.name not in {"paired_targets.npz", "agile_pair_manifest.json", "handoff_frames.csv", "physics"}:
            if asset.is_dir():
                shutil.copytree(asset, args.out / asset.name)
            else:
                shutil.copy2(asset, args.out / asset.name)
    np.savez_compressed(args.out / "paired_targets.npz", **pair)
    seed = args.out / "execution_seed.npz"
    np.savez_compressed(seed, source_frames=frames, base_world_se2=base, arm_joints_rad=arm)
    manifest["native_pair_sha256"] = pair_sha
    manifest["pair_sha256"] = sha(args.out / "paired_targets.npz")
    manifest["execution_handoff"] = dict(events, object_id=object_id, seed_sha256=sha(seed),
                                         stage0_ik_csv_sha256=sha(args.stage0_csv),
                                         target_support=str(pair["support_ids"][release]),
                                         open_width_m=open_width, closed_width_m=close_width,
                                         object_width_m=width,
                                         T_object_pad=local.tolist())
    (args.out / "agile_pair_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
