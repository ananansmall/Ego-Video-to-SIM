"""Compose source / frozen texture render / calibrated texture render rows."""
from pathlib import Path
import sys

import cv2
import imageio.v3 as iio
import numpy as np

directory = Path(sys.argv[1])
before, after = [[im for im in iio.imiter(directory / name / "source_camera_replay.mp4")]
                 for name in ("before", "after")]
if not before or len(before) != len(after):
    raise ValueError("The two render timelines do not match")
width = before[0].shape[1] // 2
sheet = np.vstack([np.hstack([old, new[:, width:]]) for old, new in zip(before, after)])
cv2.imwrite(str(directory / "texture_ab.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
print(f"Built A/B sheet with {len(before)} decoded source-matched rows")
