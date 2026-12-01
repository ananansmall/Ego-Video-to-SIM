"""Replay source-indexed RAS, SAM3D, and original hand retarget estimates."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation, Slerp
import torch
import trimesh


def transform(rotation, translation):
    value = np.broadcast_to(np.eye(4), (len(translation), 4, 4)).copy()
    value[:, :3, :3], value[:, :3, 3] = rotation, translation
    return value


def interpolate(values, keys, timeline):
    return np.column_stack([np.interp(timeline, keys, values[:, axis]) for axis in range(values.shape[1])])


def rotations(values, keys, timeline):
    return Slerp(keys, Rotation.from_matrix(values))(np.clip(timeline, keys[0], keys[-1])).as_matrix()


def load_masks(track, asset, video):
    with (track / "frames.json").open() as stream:
        source = json.load(stream)["source"]
    if Path(source).resolve() != video:
        raise ValueError("SAM3 identity track and video differ")
    with (track / "tracks.csv").open() as stream:
        return {int(row["source_frame"]): track / row["mask"] for row in csv.DictReader(stream)
                if int(row["track_id"]) == asset["track_id"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--ef3r", type=Path, required=True)
    p.add_argument("--ras", type=Path, required=True)
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--sam3", type=Path, required=True)
    p.add_argument("--sam3d", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--stride", type=int, default=6)
    p.add_argument("--meters-per-unit", type=float, required=True)
    p.add_argument("--hand", choices=("left", "right"), default="right")
    a = p.parse_args()
    a.video = a.video.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    repo = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repo / "examples/egoexplore/ep5/replay-oven-agile.fill-high"))
    from cb_svd_retarget import svd_gripper_pose

    ef = torch.load(a.ef3r, map_location="cpu", weights_only=True, mmap=True)
    if Path(ef["video_path"]).resolve() != a.video:
        raise ValueError("EgoFound3R checkpoint and video differ")
    source = np.asarray(ef["source_frame_indices"], int)
    if a.stride < 1 or not np.array_equal(source, np.arange(len(source))) or not 0 <= a.first < a.last < len(source):
        raise ValueError("Need an ordered range and known exact source IDs")
    timeline = np.arange(a.first, a.last + 1, a.stride)
    fps = float(ef["fps"])
    with np.load(a.ras, allow_pickle=False) as npz:
        frame_ids, atlas, K, pointmap, conf = (npz[k] for k in ("source_frames", "w2c", "K_mean", "points", "confidence"))
    align = json.loads(a.alignment.read_text())
    gravity = np.asarray(align["R"])
    origin = np.asarray(align["t"])
    camera_rots = gravity @ atlas[:, :3, :3].transpose(0, 2, 1)
    raw_centers = -np.einsum("nji,nj->ni", atlas[:, :3, :3], atlas[:, :3, 3])
    camera_centers = (raw_centers @ gravity.T + origin) * a.meters_per_unit
    frames = source[a.first : a.last + 1]
    R = rotations(camera_rots, frame_ids, frames)
    cam = interpolate(camera_centers, frame_ids, frames)
    sample = timeline - a.first

    asset = json.loads((a.sam3d / "reconstruction.json").read_text())
    masks = load_masks(a.sam3, asset, a.video)
    mesh = trimesh.load(a.sam3d / "bottle_candidate.glb", force="mesh")
    local_pose = np.load(a.sam3d / "T_camera_mesh.npy")
    anchor_row = int(np.flatnonzero(frame_ids == asset["source_frame"])[0])
    xyz, bottle_rows = [], []
    for i, f in enumerate(frame_ids):
        if f not in masks or f < a.first or f > a.last:
            continue
        mask = cv2.imread(str(masks[f]), cv2.IMREAD_GRAYSCALE)
        dims = pointmap.shape[2:0:-1]
        mask = cv2.resize(mask, tuple(dims), interpolation=cv2.INTER_NEAREST) > 0
        mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        points = pointmap[i][mask].astype(float)
        quality = conf[i][mask]
        good = np.isfinite(points).all(1) & np.isfinite(quality) & (quality >= np.median(quality)) if len(points) else []
        points = points[good]
        if len(points) < 30:
            continue
        xyz.append((np.median(points, axis=0) @ gravity.T + origin) * a.meters_per_unit)
        bottle_rows.append(i)
    if len(xyz) < 3 or anchor_row not in bottle_rows:
        raise ValueError("Bottle lacks same-source RAS observations or asset reference anchor")
    keys = frame_ids[bottle_rows]
    xyz = np.asarray(xyz)
    anchored_center = xyz[bottle_rows.index(anchor_row)]
    anchor_distance = (anchored_center - camera_centers[anchor_row]) @ camera_rots[anchor_row, :, 2]
    mesh_scale = np.linalg.norm(local_pose[:3, 0]) * anchor_distance / local_pose[2, 3]
    if not np.isfinite(mesh_scale) or mesh_scale <= 0:
        raise ValueError("Object reference has invalid metric depth")
    world_obj_rotation = camera_rots[anchor_row] @ Rotation.from_matrix(local_pose[:3, :3] / np.linalg.norm(local_pose[:3, 0])).as_matrix()
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(mesh_scale)
    mesh.export(a.out / "bottle_metric.glb")

    object_xyz = interpolate(xyz, keys, timeline)
    for lo, hi in zip(keys[:-1], keys[1:]):
        if hi - lo > fps:
            # An off-camera object remains at the last observed location.
            object_xyz[(timeline > lo) & (timeline < hi)] = xyz[np.searchsorted(keys, lo)]
    object_rotation = np.broadcast_to(world_obj_rotation, (len(timeline), 3, 3))

    hand_idx = {"left": 0, "right": 1}[a.hand]
    joints = np.asarray(ef["hand_joint_xyz_metric_full"], float)[frames, hand_idx][:, [0, 4, 8]]
    quality = np.asarray(ef["hand_metric_valid_full"], bool)[frames, hand_idx]
    quality &= ~np.asarray(ef["hand_missing_fill_full"], bool)[frames, hand_idx]
    quality &= np.isfinite(joints).all(axis=(1, 2)) & (joints[:, :, 2] > .03).all(axis=1)
    quality &= np.linalg.norm(joints[:, 1] - joints[:, 2], axis=1) > 1e-4
    if quality.sum() < 3:
        raise ValueError("Not enough observed frames on selected source hand")
    world_hand = joints[quality] @ R[quality].transpose(0, 2, 1) + cam[quality, None, :]
    estimates = [svd_gripper_pose(*points) for points in world_hand]
    target_xyz, target_rot, fingers = zip(*estimates)
    pad = interpolate(np.asarray(target_xyz), frames[quality], timeline)
    pad = median_filter(pad, size=(3, 1), mode="nearest")
    pad_rotation = rotations(np.asarray(target_rot), frames[quality], timeline)
    gap = interp_gap = np.interp(timeline, frames[quality], np.asarray(fingers))
    grip = np.column_stack([gap, interp_gap])

    # Use the horizontal translation of the reconstructed wearer camera to
    # drive the base; heading faces the observed hand during the playback.
    base_xy = gaussian_filter1d(cam[sample, :2], sigma=1.6, axis=0, mode="nearest")
    ray = pad[:, :2] - base_xy
    camera_forward = R[sample, :2, 2]
    ray[np.linalg.norm(ray, axis=1) < .10] = camera_forward[np.linalg.norm(ray, axis=1) < .10]
    yaw = gaussian_filter1d(np.unwrap(np.arctan2(ray[:, 1], ray[:, 0])), sigma=1.6, mode="nearest")
    base_xy -= .12 * np.column_stack([np.cos(yaw), np.sin(yaw)])
    observed = np.isin(timeline, list(masks))
    np.savez_compressed(a.out / "stage0_trace.npz", src_frames=timeline, video_fps=fps,
                        playback_fps=fps / a.stride, base_se2=np.column_stack([base_xy, yaw]),
                        T_world_pad=transform(pad_rotation, pad), grip=grip,
                        T_world_object=transform(object_rotation, object_xyz),
                        object_ids=np.full(len(timeline), f"sam3_track_{asset['track_id']}"),
                        object_visible=np.ones(len(timeline), bool), object_observed=observed,
                        object_depth_anchors=keys, hand_observed=quality[sample],
                        T_world_source_camera=transform(R[sample], cam[sample]))
    cloud = trimesh.load(a.cloud, process=False)
    points = np.asarray(cloud.vertices) * a.meters_per_unit
    rgb = np.asarray(cloud.colors)[:, :3]
    good = np.isfinite(points).all(1) & (points[:, 2] > -.12) & (points[:, 2] < 3.2)
    points, rgb = points[good], rgb[good]
    _, keep = np.unique(np.floor(points / .027).astype(np.int32), axis=0, return_index=True)
    np.savez_compressed(a.out / "scene_points.npz", xyz=points[keep].astype(np.float32), rgb=rgb[keep].astype(np.uint8))
    report = dict(source=str(a.video), frame_range=timeline[[0,-1]].tolist(), frames=len(timeline),
                  r1_target_hand=a.hand, original_retarget="cb_svd_retarget.svd_gripper_pose",
                  hand_observed_source_frames=int(quality.sum()), sample_hand_observed=int(quality[sample].sum()),
                  object_depth_frames=keys.tolist(), scene_point_count=len(keep),
                  raw_RAS_scale_m_per_unit=a.meters_per_unit,
                  bottle_asset=str((a.sam3d / "bottle_candidate.glb").resolve()),
                  bottle_mesh_extent_m=mesh.extents.tolist(), bottle_orientation="fixed source-frame orientation",
                  base_xy_span_m=np.ptp(base_xy, axis=0).tolist(),
                  base_path_m=float(np.linalg.norm(np.diff(base_xy,axis=0),axis=1).sum()),
                  status="kinematic_reference", gravity_frame="RAS aligned", object_motion="independent RAS/SAM3 track")
    (a.out / "stage0_provenance.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
