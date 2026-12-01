"""Repair short retarget orientation jumps and join exact source-frame contact anchors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def arrays(path):
    with np.load(path, allow_pickle=False) as content:
        return dict(content)


def angular_steps(rotation):
    return (rotation[:-1].inv() * rotation[1:]).magnitude()


def palm_rotation(observations, frames, camera, hand, valid):
    import torch

    capture = torch.load(observations, map_location="cpu", weights_only=True, mmap=True)
    ids = np.asarray(capture["source_frame_indices"], int)
    rows = np.searchsorted(ids, frames)
    if np.any(rows >= len(ids)) or not np.array_equal(ids[rows], frames):
        raise ValueError("Hand observations do not contain the exact source IDs")
    joints = np.asarray(capture["hand_joint_xyz_metric_full"])[rows, hand][:, [0, 5, 9, 17]]
    x = joints[:, 2] - joints[:, 0]
    z = np.cross(x, joints[:, 3] - joints[:, 1])
    valid = valid & np.isfinite(joints).all(axis=(1, 2))
    valid &= (np.linalg.norm(x, axis=1) > 1e-5) & (np.linalg.norm(z, axis=1) > 1e-6)
    x, z = x[valid], z[valid]
    if len(x) < 2:
        raise ValueError("Need at least two geometrically valid palm observations")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    estimates = Rotation.from_matrix(np.stack([x, np.cross(z, x), z], axis=2))
    world = Rotation.from_matrix(camera[valid, :3, :3]) * estimates
    keys = frames[valid]
    return Slerp(keys, world)(np.clip(frames, keys[0], keys[-1])), valid


def repair(raw, palm, valid, jump, radius):
    rx = raw.as_matrix()
    flagged = np.flatnonzero(angular_steps(raw) > jump) + 1
    windows = []
    for k in flagged:
        lo, hi = max(0, k - radius), min(len(rx) - 1, k + radius)
        if windows and lo <= windows[-1][1]:
            windows[-1][1] = hi
        else:
            windows.append([lo, hi])
    for lo, hi in windows:
        ix = np.arange(lo, hi + 1)
        geodesic = Slerp([lo, hi], raw[[lo, hi]])(ix)
        if valid[ix].sum() >= 3:
            # Estimate the short-span palm path with a symmetric local mean.
            smoothed = Rotation.concatenate([
                palm[max(lo, k - 2):min(hi, k + 2) + 1].mean() for k in ix
            ])
            bias = smoothed[[0, -1]].inv() * raw[[lo, hi]]
            reconstructed = smoothed * Slerp([lo, hi], bias)(ix)
            if angular_steps(reconstructed).max() <= jump:
                geodesic = reconstructed
        rx[lo + 1:hi] = geodesic.as_matrix()[1:-1]
    return rx, windows, flagged


def join_anchors(trace, anchor, blend, max_gap):
    frames = trace["src_frames"]
    source = np.asarray(anchor["src_frames"], int)
    if len(source) < 1 or np.any(np.diff(source) <= 0):
        raise ValueError("Contact anchor source frames must be nonempty and increasing")
    idx = np.searchsorted(frames, source)
    if np.any(idx >= len(frames)) or not np.array_equal(frames[idx], source):
        raise ValueError("Contact anchor source IDs are absent from the trace")
    split = np.split(np.arange(len(idx)), np.flatnonzero(np.diff(source) > max_gap) + 1)
    spans = []
    for group in split:
        knots = idx[group]
        begin, end = int(knots[0]), int(knots[-1])
        lo, hi = max(0, begin - blend), min(len(frames) - 1, end + blend)
        span = np.arange(lo, hi + 1)
        t = np.clip(span, begin, end)
        weight = np.clip(1 - np.abs(span - t) / max(blend, 1), 0, 1)
        weight = weight * weight * (3 - 2 * weight)
        for key in ("T_world_pad", "T_world_object"):
            dest = trace[key]
            src = anchor[key][group]
            pos = np.column_stack([np.interp(t, knots, col) for col in src[:, :3, 3].T])
            rotations = Rotation.from_matrix(src[:, :3, :3])
            candidate = Slerp(knots, rotations)(t) if len(knots) > 1 else rotations[np.zeros(len(t), int)]
            current = Rotation.from_matrix(dest[span, :3, :3])
            delta = (current.inv() * candidate).as_rotvec()
            dest[span, :3, :3] = (current * Rotation.from_rotvec(weight[:, None] * delta)).as_matrix()
            dest[span, :3, 3] += weight[:, None] * (pos - dest[span, :3, 3])
            dest[knots] = src
        grip = np.column_stack([np.interp(t, knots, col) for col in anchor["grip"][group].T])
        trace["grip"][span] += weight[:, None] * (grip - trace["grip"][span])
        trace["grip"][knots] = anchor["grip"][group]
        spans.append([int(frames[lo]), int(frames[hi])])
    for key in ("T_world_pad", "T_world_object", "grip"):
        if not np.array_equal(trace[key][idx], anchor[key]):
            raise ValueError(f"Contact anchors changed for {key}")
    return spans


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("observations", type=Path)
    cli.add_argument("anchors", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--hand", type=int, choices=(0, 1), default=1)
    cli.add_argument("--jump-deg", type=float, default=40.)
    cli.add_argument("--repair-radius-sec", type=float, default=.20)
    cli.add_argument("--blend-sec", type=float, default=.27)
    cli.add_argument("--max-anchor-gap-sec", type=float, default=.42)
    args = cli.parse_args()
    trace = arrays(args.raw)
    frames = np.asarray(trace["src_frames"], int)
    fps = float(trace["video_fps"])
    if not np.array_equal(np.diff(frames), np.ones(len(frames) - 1, int)):
        raise ValueError("Use consecutive original source frames, not an upsampled trajectory")
    palm, valid = palm_rotation(args.observations, frames, trace["T_world_source_camera"],
                                args.hand, trace["hand_observed"].astype(bool))
    raw = Rotation.from_matrix(trace["T_world_pad"][:, :3, :3])
    fixed, windows, flagged = repair(raw, palm, valid, np.deg2rad(args.jump_deg),
                                    max(1, round(args.repair_radius_sec * fps)))
    trace["T_world_pad"][:, :3, :3] = fixed
    fixed_angle = np.rad2deg(angular_steps(Rotation.from_matrix(fixed)))
    spans = join_anchors(trace, arrays(args.anchors), max(1, round(args.blend_sec * fps)),
                         max(1, round(args.max_anchor_gap_sec * fps)))
    final_angle = np.rad2deg(angular_steps(Rotation.from_matrix(trace["T_world_pad"][:, :3, :3])))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **trace)
    report = {
        "method": "bounded palm-assisted SO(3) reconnection, exact source-frame contact anchors",
        "video_fps": fps,
        "frames": [int(frames[0]), int(frames[-1])],
        "raw_max_step_deg": float(np.rad2deg(angular_steps(raw)).max()),
        "repair_max_step_deg": float(fixed_angle.max()),
        "final_max_step_deg": float(final_angle.max()),
        "repair_max_inside_windows_deg": [
            float(fixed_angle[lo:hi].max()) for lo, hi in windows
        ],
        "flagged_source_frames": frames[flagged].tolist(),
        "repair_intervals": [[int(frames[lo]), int(frames[hi])] for lo, hi in windows],
        "contact_intervals": spans,
        "anchor_sha256": hashlib.sha256(args.anchors.read_bytes()).hexdigest(),
        "exact_contact_source_frames": arrays(args.anchors)["src_frames"].tolist(),
        "diagnostic_only": True,
    }
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
