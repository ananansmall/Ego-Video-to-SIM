"""Prepare native object A/B poses on the exact source-camera render timeline."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_result(path):
    manifest = json.loads((path / "scene_input.json").read_text())
    with np.load(path / "aligned/camera_data.npz", allow_pickle=False) as camera:
        source = np.array([manifest["frames_map"][str(int(i))] for i in camera["prediction_frame_ids"]])
    with np.load(path / "aligned/object_poses.npz", allow_pickle=False) as poses:
        if not np.isclose(float(poses["object_scale"]), 1.):
            raise ValueError("Renderer inputs expect the original shared mesh scale")
        value = poses["object_poses_in_cam"]
    return source, value, np.asarray(manifest["camera_K"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage0", type=Path)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    before_ids, before, before_K = load_result(a.before)
    after_ids, after, after_K = load_result(a.after)
    if not np.array_equal(before_ids, after_ids) or not np.array_equal(before_K, after_K):
        raise ValueError("Compare only exact source-matched native outputs with the same camera")
    with np.load(a.stage0 / "stage0_trace.npz", allow_pickle=False) as z:
        full = z["src_frames"]
        rows = np.searchsorted(full, before_ids)
        if np.any(rows == len(full)) or not np.array_equal(full[rows], before_ids):
            raise ValueError("Original R1 joint trace is missing an exact source frame")
        subset = {key: z[key] for key in z.files}
    subset = {key: value[rows] if key != "object_depth_anchors" and value.ndim and len(value) == len(full)
              else value for key, value in subset.items()}
    camera = subset["T_world_source_camera"]
    a.out.mkdir(parents=True, exist_ok=False)
    for key, value in (("before", before), ("after", after)):
        subset["T_world_object"] = camera @ value
        np.savez_compressed(a.out / (key + ".npz"), **subset)
    with (a.stage0 / "render_v2/stage0_frame_errors.csv").open() as stream:
        source_rows = csv.DictReader(stream)
        with (a.out / "joint_rows.csv").open("w") as target:
            writer = csv.DictWriter(target, fieldnames=source_rows.fieldnames)
            writer.writeheader()
            writer.writerows(row for row in source_rows if int(row["source_frame"]) in before_ids)


if __name__ == "__main__":
    main()
