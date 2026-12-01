"""Expose two exact R1 inspection frames as a static scene and wrist contact sheet."""
from pathlib import Path
import sys

import cv2
import imageio.v3 as iio
import numpy as np

render, out = map(Path, sys.argv[1:])
scene = list(iio.imiter(render / "stage0_replay.mp4"))
wrist = list(iio.imiter(render / "stage0_wrist.mp4"))
if len(scene) != 2 or len(wrist) != len(scene):
    raise ValueError("Expected two exact diagnostic frames in both render streams")
for key, rows in (("scene", scene), ("wrist", wrist)):
    panel = np.vstack(rows) if key == "scene" else np.hstack(rows)
    cv2.imwrite(str(out / f"R1_geometry_{key}_frames.jpg"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
