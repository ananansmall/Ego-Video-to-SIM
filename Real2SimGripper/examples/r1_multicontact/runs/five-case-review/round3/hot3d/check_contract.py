"""Freeze alignment and temporal provenance from the actual EF3R checkpoint run."""
from pathlib import Path
import json
import torch
import numpy as np

out = Path(__file__).resolve().parent
p = torch.load(out/"ef3r/inference_output.pt",map_location="cpu",weights_only=False)
assert np.array_equal(p["source_frame_indices"].numpy(), np.arange(150))
assert p["scale_contract"]["hand_xyz"] == "meter"
assert p["video_path"] == str(out/"002088_rgb_rectified.mp4")
cal = np.load(out/"calibration_gt.npz")
K = p["hand_projection_K_full"].float().numpy()
np.testing.assert_allclose(K,cal["K"], rtol=1e-5,atol=1e-4)
np.testing.assert_allclose(p["timestamps_sec"].numpy(),np.arange(150)/30,atol=1e-7)
np.testing.assert_allclose(p["joint_xyz"].float().numpy(), np.load(out/"ef3r/hands/joint_xyz_cam.npy"),equal_nan=True)
def flat(x):
    return x.detach().cpu().reshape(-1).tolist()
rec = dict(source_frame_indices=flat(p["source_frame_indices"]),high_frame_indices=flat(p["high_frame_indices"]),
           global_frame_indices=flat(p["global_frame_indices"]),scale_contract=p["scale_contract"],
           left_right=["left","right"], rates={k:p[k] for k in ("r_fps","h_fps","g_fps")},
           source_camera_pose="Model camera estimated from RGB. Registered only to official camera at F0 for optional odometry comparison.",
           canonical_measurement="Model camera-space metric hand positions composed with official per-frame camera poses",
           metric_hand_contract={k:v for k,v in p["metric_predictions"]["hand"].items() if isinstance(v,(str,bool,int,float))})
(out/"model_contract.json").write_text(json.dumps(rec,indent=2))
print("Validated calibration, metre contract, frame identity, timebase and exported joints.")

