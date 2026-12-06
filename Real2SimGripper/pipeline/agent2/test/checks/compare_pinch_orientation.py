"""Compare orientation hypotheses on closed, sparsely observed right-hand intervals."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from pipeline.agent3.stage0.hand_landmark_retarget import anatomical_wrist
from pipeline.validate_mobile_suite import digest


def angle_steps(rotations):
    relative = rotations[:-1].transpose(0, 2, 1) @ rotations[1:]
    return np.rad2deg(Rotation.from_matrix(relative).magnitude())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path, help="new diagnostic directory")
    parser.add_argument("--hand-frames", required=True, type=int, nargs="+",
                        help="source frames with independently verified hand anchors")
    args = parser.parse_args()
    with np.load(args.trace, allow_pickle=False) as data:
        trace = dict(data)
    with np.load(args.pair, allow_pickle=False) as pair:
        frames = pair["src_frames"]
        np.testing.assert_array_equal(frames, trace["src_frames"])
        if not np.all(frames[1:] > frames[:-1]):
            raise ValueError("Expected increasing source frames")
        anchors = np.searchsorted(frames, args.hand_frames)
        if (len(anchors) < 2 or np.any(anchors >= len(frames)) or np.any(np.diff(anchors) <= 0)
                or not np.array_equal(frames[anchors], args.hand_frames)):
            raise ValueError("Hand anchors must be ordered distinct source frames in the trace")
        pad = trace["T_world_pad"]
        original = pad[:, :3, :3]
        joints = pair["world_joints"]
        palm, valid = anatomical_wrist(joints[:, 0], joints[:, 9], joints[:, 2])
        camera = pair["R_c2w"]
        closed = (pair["grip_retarget"] == 0).all(axis=1)
        execution = pair["T_world_pad"][:, :3, :3]

    palm_trial = original.copy()
    camera_trial = original.copy()
    intervals = []
    for left, right in zip(anchors[:-1], anchors[1:]):
        rows = np.arange(left + 1, right)
        if not closed[rows].any():
            continue
        sl = slice(left, right + 1)
        before = original[sl]
        # Test the simple causal palm hold only inside saturated runs.
        starts = rows[closed[rows] & ((rows == left + 1) | ~closed[rows-1])]
        for start in starts:
            last = start
            while last < right and closed[last] and valid[last]:
                last += 1
            if valid[start-1]:
                palm_trial[start:last] = palm[start:last] @ palm[start-1].T @ original[start-1]
        # Offline alternative interpolates rotations, expressed in each anchor's source camera.
        ends = np.array([left, right])
        local = camera[ends].transpose(0, 2, 1) @ original[ends]
        interp = Slerp(frames[ends], Rotation.from_matrix(local))
        camera_trial[rows] = camera[rows] @ interp(frames[rows]).as_matrix()
        intervals.append(dict(first=int(frames[left]), last=int(frames[right]),
                              step_end_frames=frames[left+1:right+1].tolist(),
                              frozen_step_deg=angle_steps(before).tolist(),
                              palm_step_deg=angle_steps(palm_trial[sl]).tolist(),
                              anchor_interp_step_deg=angle_steps(camera_trial[sl]).tolist(),
                              execution_pair_step_deg=angle_steps(execution[sl]).tolist()))

    args.out.mkdir(parents=True, exist_ok=False)
    for name, rotations in (("palm", palm_trial), ("anchor_interp", camera_trial)):
        np.testing.assert_array_equal(rotations[anchors], original[anchors])
        target = pad.copy()
        target[:, :3, :3] = rotations
        np.savez_compressed(args.out / (name + ".npz"), **dict(trace, T_world_pad=target))
    result = dict(pair_sha256=digest(args.pair), trace_sha256=digest(args.trace),
                  hand_anchor_source_frames=args.hand_frames, intervals=intervals,
                  changed_rows={name: frames[np.any(r != original, axis=(1, 2))].tolist()
                                for name, r in (("palm", palm_trial), ("anchor_interp", camera_trial))})
    (args.out / "comparison.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
