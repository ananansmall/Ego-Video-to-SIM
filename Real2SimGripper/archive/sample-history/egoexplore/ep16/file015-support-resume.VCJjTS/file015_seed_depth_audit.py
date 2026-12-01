"""Compare stage-0 seed depth with matched source regions, before contact optimization."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("attempt", type=Path)
    p.add_argument("scene", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    info = json.loads((a.attempt / "agile_result_no_dino/scene_input.json").read_text())
    idx = {int(local): int(source) for local, source in info["frames_map"].items()}
    with np.load(a.scene, allow_pickle=False) as z:
        dense = {name: z[name] for name in ("source_frames", "depth", "confidence")}
    with np.load(a.attempt / "seed_aligned/camera_data.npz", allow_pickle=False) as z:
        source_rgbd = z["rgbd"]
    paths = {what: sorted((a.attempt / "seq_native/mask" / what).glob("*.png")) for what in ("object", "hand")}
    out = []
    for i, frame in sorted(idx.items()):
        exact = int(np.flatnonzero(dense["source_frames"] == frame)[0])
        moge = source_rgbd[i, :, :, 3]
        size = moge.shape[::-1]
        ras = cv2.resize((info["depth_scale"] * dense["depth"][exact]).astype(np.float32), size)
        conf = cv2.resize((dense["confidence"][exact] > 1.5).astype(np.uint8), size,
                          interpolation=cv2.INTER_NEAREST) > 0
        obj = cv2.imread(str(paths["object"][i]), cv2.IMREAD_GRAYSCALE) > 0
        hand = cv2.imread(str(paths["hand"][i]), cv2.IMREAD_GRAYSCALE) > 0
        reliable = (ras > 0) & (moge > 0) & conf
        inner = cv2.erode(obj.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~hand
        near = cv2.dilate(obj.astype(np.uint8), np.ones((161, 161), np.uint8)).astype(bool) & ~(obj | hand)
        static = ~cv2.dilate((obj | hand).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
        row = dict(source_frame=frame)
        for label, region in (("visible_object", inner), ("bottle_neighborhood", near), ("global_background", static)):
            good = region & reliable
            row[label] = dict(pixel_count=int(good.sum()))
            if good.any():
                row[label].update(ras_minus_moge_median_mm=float(np.median(ras[good] - moge[good]) * 1000),
                                  ras_depth_median_m=float(np.median(ras[good])),
                                  moge_depth_median_m=float(np.median(moge[good])))
        out.append(row)
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
