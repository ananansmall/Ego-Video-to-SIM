"""Keep the task area and static multi-view RAS voxels for Stage 0 rendering."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ras", type=Path)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--meters-per-unit", type=float, required=True)
    args = parser.parse_args()
    with np.load(args.trace, allow_pickle=False) as trace:
        route = trace["base_se2"][:, :2]
    lo, hi = route.min(0) - 1.2, route.max(0) + 1.2
    aligned = json.loads(args.alignment.read_text())
    R, origin = np.asarray(aligned["R"]), np.asarray(aligned["t"])
    with np.load(args.ras, allow_pickle=False) as data:
        raw, rgb, conf = (data[key][:, ::3, ::3] for key in ("points", "rgb", "confidence"))
    clouds = (raw @ R.T + origin) * args.meters_per_unit
    keys, colors, positions = [], [], []
    for cloud, color, score in zip(clouds, rgb, conf):
        selected = (np.isfinite(cloud).all(2) & (score >= np.nanquantile(score, .48))
                    & (cloud[:, :, 2] > .025) & (cloud[:, :, 2] < 2.4)
                    & (cloud[:, :, :2] >= lo).all(2) & (cloud[:, :, :2] <= hi).all(2))
        points = cloud[selected]
        voxels = np.floor(points / .028).astype(np.int32)
        _, index = np.unique(voxels, axis=0, return_index=True)
        keys.append(voxels[index])
        colors.append(color[selected][index])
        positions.append(points[index])
    _, inverse, counts = np.unique(np.vstack(keys), axis=0, return_inverse=True, return_counts=True)
    sum_xyz = np.column_stack([np.bincount(inverse, weights=column) for column in np.vstack(positions).T])
    sum_color = np.column_stack([np.bincount(inverse, weights=column) for column in np.vstack(colors).T])
    static = counts >= 2
    xyz = sum_xyz[static] / counts[static, None]
    rgb = sum_color[static] / counts[static, None]
    if rgb.max() <= 1:
        rgb *= 255
    if len(xyz) < 1000:
        raise ValueError("No meaningful static scene in the R1 path crop")
    np.savez_compressed(args.out, xyz=xyz.astype(np.float32), rgb=np.rint(rgb).astype(np.uint8))
    print(f"{len(xyz)} static RAS voxels across {len(clouds)} source views; XY {xyz[:, :2].min(0)} to {xyz[:, :2].max(0)}.")


if __name__ == "__main__":
    main()
