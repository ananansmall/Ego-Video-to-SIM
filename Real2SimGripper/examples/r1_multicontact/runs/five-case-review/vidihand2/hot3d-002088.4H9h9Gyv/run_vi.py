"""Run the released ViDiHand2 joint model on the exact HOT3D validation clip."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from utils.io import load_sample
from vidihand_v2.inference import load_model

src, out = map(Path, sys.argv[1:])
with np.load(src / "calibration_gt.npz", allow_pickle=False) as ref:
    camera = dict(K=ref["K"], source_frame_ids=ref["src_frames"], fps=30., size=(512, 512))
    np.testing.assert_array_equal(camera["source_frame_ids"], np.arange(150))
video = load_sample(src / "002088_rgb_rectified.mp4", camera)
print("INPUT", video["video"].shape, flush=True)
started = time.monotonic()
model = load_model()
print("MODEL_READY", round(time.monotonic()-started, 2), flush=True)
pred = model(video, fit_mano=False)["joint"]
np.testing.assert_array_equal(pred["source_frame_ids"], camera["source_frame_ids"])
assert pred["joints3d"].shape == (150, 2, 21, 3)
np.savez_compressed(out / "prediction.npz", **pred)
result = dict(seconds=time.monotonic()-started, source_video=str(src / "002088_rgb_rectified.mp4"),
              frames=150, valid_frames_by_side=pred["valid"].sum(axis=0).tolist(),
              checkpoint="vidihand_v2", fit_mano=False)
(out / "inference_summary.json").write_text(json.dumps(result, indent=2)+"\n")
print(result, flush=True)
