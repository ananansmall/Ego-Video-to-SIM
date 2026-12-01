"""Compare a registered execution package against its frozen Stage 0 and unmodified merge."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def check(package, merge_only, stage0):
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    manifest = json.loads((package / "agile_pair_manifest.json").read_text())
    handoff = manifest["execution_handoff"]
    pair_path = package / "paired_targets.npz"
    seed_path = package / "execution_seed.npz"
    assert digest(pair_path) == digest(merge_only / pair_path.name) == handoff["pair_sha256"]
    assert digest(seed_path) == handoff["seed_sha256"]
    assert digest(stage0) == manifest["stage0_sha256"] == handoff["stage0_sha256"]
    csv_path = package / "execution_seed_source.csv"
    assert digest(csv_path) == handoff["stage0_ik_csv_sha256"]
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(seed_path, allow_pickle=False) as seed, np.load(pair_path, allow_pickle=False) as pair:
        frames = pair["src_frames"]
        np.testing.assert_array_equal(frames, seed["source_frames"])
        np.testing.assert_array_equal(frames, [int(row["source_frame"]) for row in rows])
        for field, columns in (
                ("base_world_se2", ["base_fk_x_m", "base_fk_y_m", "base_fk_yaw_rad"]),
                ("arm_joints_rad", [f"{group}_joint_{i}_rad" for group, count in
                                    (("right_arm", 6), ("torso", 4)) for i in range(1, count + 1)])):
            np.testing.assert_array_equal(seed[field], [[float(row[k]) for k in columns] for row in rows])
    print(f"PASS: identical pair, verified Stage 0, {len(rows)} source-aligned execution IK rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("package", "merge_only", "stage0"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    check(args.package, args.merge_only, args.stage0)
