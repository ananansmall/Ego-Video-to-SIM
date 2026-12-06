"""Check the standalone observation schema; raw-to-execution checks use handoff_checks.py."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hand"))
from handoff_checks import check_observations
from source_video import verify_source_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    with np.load(args.observations, allow_pickle=False) as obs:
        digest = verify_source_video(args.video, {"video_sha256": obs["video_sha256"].item()})
        print("PASS", check_observations(obs, digest))


if __name__ == "__main__":
    main()
