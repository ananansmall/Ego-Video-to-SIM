"""Export EgoFound3R contact evidence on the original, calibrated HOT3D frame grid."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inference", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    # This file is the known local EgoFound3R export from round3/hot3d.
    payload = torch.load(args.inference, map_location="cpu", weights_only=False)
    hand = payload["metric_predictions"]["hand"]
    frames = payload["source_frame_indices"].numpy()
    times = payload["timestamps_sec"].numpy()
    probability = hand["joint_contact_probability"].float().numpy()
    valid = hand["valid"].bool().numpy()
    with np.load(args.calibration, allow_pickle=False) as cal:
        np.testing.assert_array_equal(frames, cal["src_frames"])
        timestamp_ns = cal["source_timestamp_ns"].copy()
    if probability.shape != (*valid.shape, 21) or len(valid) != len(frames) or valid.shape[1] != 2:
        raise ValueError("contact probability and valid masks do not share the source frame grid")

    # A probability >= 0.5 is a contact-head candidate, not a validated event.
    threshold = .5
    joint_candidate = probability >= threshold
    candidate = joint_candidate.any(axis=-1) & valid
    distance = hand.get("vertex_contact_distance_metric")
    vertex_near = ((distance < .02).float().mean(-1).numpy() if distance is not None
                   else np.full_like(valid, np.nan, dtype=float))
    with (args.output / "contact_candidates.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["source_frame", "timestamp_ns", "time_s", "side", "ef3r_valid",
                         "joint_contact_max", "candidate_joint_ids", "vertex_near_20mm_fraction",
                         "contact_candidate"])
        for i, frame in enumerate(frames):
            for side, name in enumerate(("left", "right")):
                writer.writerow([frame, timestamp_ns[i], times[i], name, int(valid[i, side]),
                                 float(probability[i, side].max()) if valid[i, side] else "",
                                 " ".join(map(str, np.flatnonzero(joint_candidate[i, side])))
                                 if valid[i, side] else "",
                                 vertex_near[i, side] if valid[i, side] else "",
                                 int(candidate[i, side])])

    np.savez_compressed(args.output / "contact_candidates.npz", source_frames=frames,
                        source_timestamp_ns=timestamp_ns, seconds=times, valid=valid,
                        joint_contact_probability=probability, candidate=candidate)
    result = {
        "source": str(args.inference.resolve()),
        "sha256": hashlib.sha256(args.inference.read_bytes()).hexdigest(),
        "source_frames": [int(frames[0]), int(frames[-1])],
        "threshold": threshold,
        "validated_contact": False,
    }
    for side, name in enumerate(("left", "right")):
        edges = np.flatnonzero(np.diff(np.r_[0, candidate[:, side], 0]))
        result[name] = {
            "valid_frames": int(valid[:, side].sum()),
            "candidate_frames": int(candidate[:, side].sum()),
            "candidate_intervals_inclusive": [
                [int(frames[start]), int(frames[end-1])] for start, end in edges.reshape(-1, 2)
            ],
        }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
