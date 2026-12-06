"""Check the planning visibility cone against the recorded head-camera intrinsics."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage2"))
from r1_head_view import HEAD_FOV_Y, HEAD_HEIGHT, HEAD_WIDTH, outside_view


def check(camera):
    with np.load(camera, allow_pickle=False) as data:
        K = data["K_head"]
        w, h = data["head_size_wh"]
    assert (w, h) == (HEAD_WIDTH, HEAD_HEIGHT)
    fy = h / (2 * np.tan(HEAD_FOV_Y / 2))
    np.testing.assert_allclose(K, [[fy, 0., w / 2], [0., fy, h / 2], [0., 0., 1.]], rtol=1e-6)
    for u, v in ((2, 2), (w-2, h-2), (w/2, h/2), (-2, h/2), (w/2, h+2)):
        ray = np.linalg.solve(K, [u, v, 1.])
        assert bool(np.any(outside_view(ray))) == (u < 0 or v < 0 or u >= w or v >= h)
    assert np.all(outside_view(np.array([0., 0., -1.])) > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera_poses", type=Path)
    check(parser.parse_args().camera_poses)
    print("Recorded intrinsics match the planner at the center, image edges and behind-camera ray.")
