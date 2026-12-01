"""Create unfilled EgoFound3R right-hand boxes for exact-source WiLoR crops."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ef3r", type=Path)
    p.add_argument("source_map", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    data = torch.load(a.ef3r, map_location="cpu", weights_only=True, mmap=True)
    source_map = json.loads(a.source_map.read_text())
    capture = cv2.VideoCapture(str(data["video_path"]))
    width, height = (int(capture.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    mh, mw = data["image_size_hw"]
    source_indices = {int(f): i for i, f in enumerate(np.asarray(data["source_frame_indices"]))}
    records = {}
    for local, source in source_map.items():
        frame = int(source)
        i = source_indices[frame]
        valid = (bool(data["hand_metric_valid_full"][i, 1]) and not bool(data["hand_missing_fill_full"][i, 1])
                 and bool(data["hand_projection_K_valid_full"][i]))
        row = dict(source_frame=frame, box_xyxy=None, height=height, width=width, observed=valid)
        if valid:
            points = np.asarray(data["hand_joint_xyz_metric_full"][i, 1], dtype=float)
            K = np.diag([width / mw, height / mh, 1.]) @ np.asarray(data["hand_projection_K_full"][i])
            points = points[np.isfinite(points).all(1) & (points[:, 2] > .01)]
            if len(points) >= 10:
                uv = points @ K.T
                uv = uv[:, :2] / uv[:, 2, None]
                lo, hi = uv.min(axis=0), uv.max(axis=0)
                extent = hi - lo
                lo, hi = np.maximum(lo - .18 * extent, 0), np.minimum(hi + .18 * extent, [width - 1, height - 1])
                if (hi - lo >= 20).all():
                    row["box_xyxy"] = [*lo.tolist(), *hi.tolist()]
        records[local] = row
    a.out.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
