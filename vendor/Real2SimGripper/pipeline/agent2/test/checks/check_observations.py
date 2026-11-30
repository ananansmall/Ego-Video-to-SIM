"""Check source identity, frame ordering and the two-hand delivery contract."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256()
    with args.video.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    with np.load(args.observations, allow_pickle=False) as obs:
        if obs["video_sha256"].item() != digest.hexdigest():
            raise ValueError("Observations belong to another source video")
        np.testing.assert_array_equal(obs["hand_side"], ["left", "right"])
        frames, times = obs["source_frames"], obs["timestamps_s"]
        joints, valid = obs["joints_camera_m"], obs["valid"]
        n = len(frames)
        if not n or frames.shape != (n,) or times.shape != (n,) or not np.isfinite(times).all():
            raise ValueError("Missing frame or timestamp")
        if np.any(np.diff(frames) <= 0) or np.any(np.diff(times) <= 0):
            raise ValueError("Non-monotonic hand timeline")
        if joints.shape != (n, 2, 21, 3) or valid.shape != (n, 2) or valid.dtype != np.bool_:
            raise ValueError("Invalid joint layout")
        if not np.isfinite(joints[valid]).all():
            raise ValueError("Invalid observed joint coordinates")
        candidate, observed = obs["contact_candidate"], obs["contact_valid"]
        if any(x.shape != (n, 2) or x.dtype != np.bool_ for x in (candidate, observed)):
            raise ValueError("Invalid contact layout")
        if (candidate & ~observed).any():
            raise ValueError("Contact without supporting observation")
        print("PASS: source and schema", n, "frames; valid hands", valid.sum(0), "contact candidates", candidate.sum(0))


if __name__ == "__main__":
    main()
