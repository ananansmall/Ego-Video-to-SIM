#!/usr/bin/env python3
"""Audit same-object, same-substep finger impulses from a public R1 drive replay."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    replay_path = root / "physics/issued_drive_replay.npz"
    with np.load(replay_path, allow_pickle=False) as trace:
        names = trace["finger_names"].astype(str).tolist()
        impulse = np.asarray(trace["finger_impulse_ns"], float)
        source_row = np.asarray(trace["source_row"], int)
        dt = float(trace["physics_timestep_s"])
        support_collision = np.asarray(trace["support_collision"], bool)
        self_collision = np.asarray(trace["self_collision"], bool)
    policy = json.loads((root / "policy.json").read_text())
    start_frame = int(policy["snapshot_source_frames"][0])
    index = {name: i for i, name in enumerate(names)}
    right = [index[f"right_gripper_finger_link{i}"] for i in (1, 2)]
    left = [index[f"left_gripper_finger_link{i}"] for i in (1, 2)]
    right_any = np.any(impulse[:, right] > 1e-6, axis=1)
    left_any = np.any(impulse[:, left] > 1e-6, axis=1)
    both = right_any & left_any
    four = np.all(impulse[:, right] > 1e-6, axis=1) & np.all(impulse[:, left] > 1e-6, axis=1)

    def longest(mask):
        best = run = 0
        for value in mask:
            run = run + 1 if value else 0
            best = max(best, run)
        return best

    rows = []
    for row in np.unique(source_row):
        mask = source_row == row
        rows.append({
            "source_frame": int(start_frame + row),
            "right_any_substeps": int(right_any[mask].sum()),
            "left_any_substeps": int(left_any[mask].sum()),
            "same_substep_both_grippers": int(both[mask].sum()),
            "same_substep_all_four_fingers": int(four[mask].sum()),
            "right_impulse_ns": np.asarray(impulse[mask][:, right].sum(0)).tolist(),
            "left_impulse_ns": np.asarray(impulse[mask][:, left].sum(0)).tolist(),
        })
    if not both.any():
        raise AssertionError("no substep contains same-object impulse on both grippers")
    sha = hashlib.sha256(replay_path.read_bytes()).hexdigest()
    receipt = json.loads((root / "physics/replay_receipt.json").read_text())
    if sha != receipt["replay_trace_sha256"]:
        raise ValueError("Replay receipt does not describe these measured impulses")
    summary = {
        "replay_trace_sha256": sha,
        "object_contact_filter": "finger impulses are recorded only when the registered object body is in the contact pair",
        "substeps": int(len(impulse)),
        "physics_timestep_s": dt,
        "right_gripper_substeps_with_contact": int(right_any.sum()),
        "left_gripper_substeps_with_contact": int(left_any.sum()),
        "both_grippers_same_substep": int(both.sum()),
        "four_fingers_same_substep": int(four.sum()),
        "longest_consecutive_both_grippers_s": longest(both) * dt,
        "longest_consecutive_four_fingers_s": longest(four) * dt,
        "right_finger_impulse_ns": impulse[:, right].sum(0).tolist(),
        "left_finger_impulse_ns": impulse[:, left].sum(0).tolist(),
        "robot_support_collision_substeps": int(support_collision.sum()),
        "unfiltered_self_collision_substeps": int(self_collision.sum()),
        "rows": rows,
    }
    (root / "contact-audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (root / "contact-audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
