import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

root = Path(__file__).resolve().parent
video = Path("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4")
ef3r = Path("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven")
frame, right = 467, 1
assert np.load(ef3r / "hands/valid.npy", allow_pickle=False)[frame, right]
source_time = float(np.load(ef3r / "camera/timestamps_sec.npy", allow_pickle=False)[frame])
pts = np.load(ef3r / "hands/joint_xyz_cam.npy", allow_pickle=False)[frame:frame+1, right:right+1]
assert pts.shape == (1, 1, 21, 3) and np.all(np.isfinite(pts))

cap = cv2.VideoCapture(str(video))
fps = cap.get(cv2.CAP_PROP_FPS)
assert fps > 0 and abs(source_time - frame/fps) < .001
for _ in range(frame+1):
    ok, img = cap.read()
    assert ok
cap.release()
h, w = img.shape[:2]
seq = root / "seq"
(seq / "rgb").mkdir(parents=True, exist_ok=True)
(seq / "moge").mkdir(parents=True, exist_ok=True)
assert cv2.imwrite(str(seq / "rgb/00000.png"), img)
K = np.load(ef3r / "camera/K_full.npy", allow_pickle=False)[frame].astype(float)
K[0] *= w / 512
K[1] *= h / 256
np.savetxt(seq / "moge/cam_K.txt", K)

ckpt = torch.load(ef3r / "inference_output.pt", map_location="cpu", weights_only=False)
verts = ckpt["hand_vertex_xyz_metric_full"][frame:frame+1, right:right+1].float().numpy()
assert verts.shape[-1] == 3 and verts.shape[:2] == (1, 1) and np.isfinite(verts).all()
subset = root / "ef3r_right" / "hands"
subset.mkdir(parents=True, exist_ok=True)
slot_padding = ((0, 0), (1, 0), (0, 0), (0, 0))
np.save(subset / "vertex_xyz_cam.npy", np.pad(verts, slot_padding))
np.save(subset / "joint_xyz_cam.npy", np.pad(pts.astype(np.float32), slot_padding))
np.save(subset / "valid.npy", np.array([[False, True]]))
digest = hashlib.sha256()
with video.open("rb") as stream:
    for block in iter(lambda: stream.read(1048576), b""):
        digest.update(block)
meta = dict(source_video=str(video), source_video_sha256=digest.hexdigest(),
            source_video_frame_id=frame, ef3r_timestamp_sec=source_time, source_video_fps=fps,
            source_ef3r_run=str(ef3r), hand_side="right", fit_input_slot=right, K_source_pixels=K.tolist(),
            scope="F467 observed contact. MANO input fit only. Bottle neck contact geometry not yet validated.")
(root / "frame_manifest.json").write_text(json.dumps(meta, indent=2)+"\n")
print(json.dumps(meta, indent=2), flush=True)
