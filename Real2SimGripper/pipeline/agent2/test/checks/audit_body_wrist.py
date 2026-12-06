"""Compare optional egocentric body wrists against registered hands and independent truth."""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.agent2.hand.source_video import sha256_file

SIDES = ("left", "right")


def read_wrists(path, *, baseline=False, video_sha=None, baseline_sha=None):
    with np.load(path, allow_pickle=False) as data:
        frames = data["source_frames"]
        if (frames.ndim != 1 or not frames.size or frames.dtype.kind not in "iu"
                or np.any(frames < 0) or np.any(frames[1:] <= frames[:-1])):
            raise ValueError(f"{path}: expected strictly increasing integer source_frames")
        if not np.array_equal(data["hand_side"], SIDES):
            raise ValueError(f"{path}: hand_side must be left, right")
        source_sha = data["video_sha256"].item()
        if not isinstance(source_sha, str) or len(source_sha) != 64 or any(
            char not in "0123456789abcdef" for char in source_sha
        ):
            raise ValueError(f"{path}: invalid video SHA")
        valid = data["valid"]
        if valid.shape != (len(frames), 2) or valid.dtype != bool:
            raise ValueError(f"{path}: invalid two-hand mask")

        if baseline:
            joints = data["world_joints"]
            filled = data["filled"]
            if data["joint_order"].item() != "openpose" or joints.shape != (len(frames), 2, 21, 3):
                raise ValueError(f"{path}: expected two OpenPose hands with wrist at joint zero")
            if filled.shape != valid.shape or filled.dtype != bool:
                raise ValueError(f"{path}: invalid filled mask")
            wrists = joints[:, :, 0]
            valid = valid & ~filled
        else:
            if source_sha != video_sha:
                raise ValueError(f"{path}: video SHA differs from baseline")
            if data["registered_hands_sha256"].item() != baseline_sha:
                raise ValueError(f"{path}: baseline SHA differs from the frozen registered hands")
            wrists = data["wrist_world_m"]

        if (wrists.shape != (len(frames), 2, 3) or wrists.dtype.kind not in "fiu"
                or not np.isfinite(wrists[valid]).all()):
            raise ValueError(f"{path}: invalid wrist coordinates on valid rows")
        return frames, wrists.astype(float, copy=False), valid, source_sha


def align_wrists(path, base_frames, video_sha, baseline_sha):
    frames, wrists, valid, _ = read_wrists(path, video_sha=video_sha, baseline_sha=baseline_sha)
    rows = np.searchsorted(base_frames, frames)
    if np.any(rows == len(base_frames)) or not np.array_equal(base_frames[rows], frames):
        raise ValueError(f"{path}: source frames outside the baseline")
    aligned = np.full((len(base_frames), 2, 3), np.nan)
    mask = np.zeros((len(base_frames), 2), dtype=bool)
    aligned[rows], mask[rows] = wrists, valid
    return aligned, mask


def distances_mm(deltas, frames):
    values = 1000 * np.linalg.norm(deltas, axis=-1)
    if not values.size:
        return {"n": 0, "p95": None, "max": None, "max_source_frame": None}
    index = int(np.argmax(values))
    return {"n": int(values.size), "p95": float(np.percentile(values, 95)),
            "max": float(values[index]), "max_source_frame": int(frames[index])}


def audit(baseline, body, reference=None):
    frames, base, base_valid, video_sha = read_wrists(baseline, baseline=True)
    baseline_sha = sha256_file(baseline)
    body_wrists, body_valid = align_wrists(body, frames, video_sha, baseline_sha)
    truth = align_wrists(reference, frames, video_sha, baseline_sha) if reference else None
    result = {"mode": "truth_comparison" if truth else "agreement_only", "video_sha256": video_sha,
              "registered_hands_sha256": baseline_sha, "body_sha256": sha256_file(body),
              "baseline_rows": len(frames), "hands": {}}
    if truth:
        result["reference_sha256"] = sha256_file(reference)
    for side, name in enumerate(SIDES):
        common = base_valid[:, side] & body_valid[:, side]
        if truth:
            common &= truth[1][:, side]
        matched = frames[common]
        a, b = base[common, side], body_wrists[common, side]
        adjacent = matched[1:] == matched[:-1] + 1
        stats = {"baseline_valid": int(base_valid[:, side].sum()),
                 "body_valid": int(body_valid[:, side].sum()),
                 "comparable_frames": matched.tolist(),
                 "body_vs_baseline_mm": distances_mm(b - a, matched),
                 "baseline_step_mm": distances_mm(np.diff(a, axis=0)[adjacent], matched[1:][adjacent]),
                 "body_step_mm": distances_mm(np.diff(b, axis=0)[adjacent], matched[1:][adjacent])}
        if truth:
            t = truth[0][common, side]
            stats["reference_valid"] = int(truth[1][:, side].sum())
            stats["baseline_vs_reference_mm"] = distances_mm(a - t, matched)
            stats["body_vs_reference_mm"] = distances_mm(b - t, matched)
        result["hands"][name] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "body", "reference"):
        parser.add_argument(f"--{name}", type=Path, required=name != "reference")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.baseline, args.body, args.reference), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
