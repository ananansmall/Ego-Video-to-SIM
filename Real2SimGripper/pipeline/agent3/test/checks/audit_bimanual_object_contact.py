"""Audit same-object contacts from both grippers on the 250 Hz physics timeline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def audit(trace_path, json_path, csv_path):
    with np.load(trace_path, allow_pickle=False) as trace:
        frames = trace["source_frames"]
        rows = trace["issued_drive_source_row"]
        substeps = trace["issued_drive_substep_in_frame"]
        time = trace["issued_drive_time_s"]
        right = trace["issued_drive_finger_impulse_ns"]
        left = trace["issued_drive_left_finger_impulse_ns"]
        expected_right = trace["bilateral_substeps"]
        expected_left = trace["bilateral_substeps_left"]
        dt = float(trace["physics_timestep_s"])
    if right.shape != left.shape or left.shape != (len(rows), 2):
        raise ValueError("Expected two finger impulses per gripper on each physics substep")
    right_touch, left_touch = right > 0., left > 0.
    touch = right_touch.any(axis=1) & left_touch.any(axis=1)
    four_fingers = right_touch.all(axis=1) & left_touch.all(axis=1)
    np.testing.assert_array_equal(np.bincount(rows, right_touch.all(axis=1), minlength=len(frames)), expected_right)
    np.testing.assert_array_equal(np.bincount(rows, left_touch.all(axis=1), minlength=len(frames)), expected_left)
    transitions = np.flatnonzero(np.diff(np.r_[False, touch, False]))
    longest = int(np.max(transitions[1::2] - transitions[::2], initial=0))
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("row", "execution_frame", "substep", "time_s",
                         "right_finger1_ns", "right_finger2_ns", "left_finger1_ns", "left_finger2_ns",
                         "both_grippers_touch", "all_four_fingers_touch"))
        writer.writerows(zip(rows, frames[rows], substeps, time, *right.T, *left.T, touch.astype(int),
                             four_fingers.astype(int)))
    summary = {
        "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "substeps": len(rows),
        "right_substeps_with_contact": int(right_touch.any(axis=1).sum()),
        "left_substeps_with_contact": int(left_touch.any(axis=1).sum()),
        "both_grippers_same_substep": int(touch.sum()),
        "both_grippers_frames": np.unique(frames[rows[touch]]).tolist(),
        "four_fingers_same_substep": int(four_fingers.sum()),
        "longest_continuous_both_grippers_s": longest * dt,
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "summary", "csv"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.trace, args.summary, args.csv)))
