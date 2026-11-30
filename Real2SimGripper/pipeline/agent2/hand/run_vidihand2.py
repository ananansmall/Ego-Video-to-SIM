"""Run ViDiHand2 with same-video intrinsics and join EgoFound3R contact evidence."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

# ViDiHand publishes MANO order plus fingertips; EgoFound3R uses wrist and
# contiguous thumb, index, middle, ring and little chains (OpenPose order).
MANO_TO_OPENPOSE = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--ef3r", type=Path, required=True, help="same-video EgoFound3R inference_output.pt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from utils.io import load_sample, load_video
    from vidihand_v2.inference import load_model

    ef = torch.load(args.ef3r, map_location="cpu", weights_only=True)
    if Path(ef["video_path"]).resolve() != args.video.resolve():
        raise ValueError("EgoFound3R output belongs to another video")
    frames = ef["source_frame_indices"].long().numpy()
    timestamps = ef["timestamps_sec"].double().numpy()
    rgb = load_video(args.video)
    if (frames.shape != (len(rgb),) or not np.array_equal(frames, np.arange(len(rgb)))
            or timestamps.shape != frames.shape or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0)):
        raise ValueError("EgoFound3R must cover every decoded source frame with ordered timestamps")
    fps = float(ef["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("EgoFound3R has no positive source FPS")

    root_K = ef.get("root_intrinsics") or {}
    if root_K.get("source") == "external":
        if not np.array_equal(root_K["frame_indices"], frames):
            raise ValueError("External camera intrinsics have a different source frame axis")
        K = root_K["K_full"].double().numpy()
        intrinsic_valid = root_K["valid_full"].bool().numpy()
        input_h, input_w = root_K["image_size_hw"]
        intrinsic_source = "same-video external calibration"
    else:
        K = ef["intrinsics_K_full"].double().numpy()
        intrinsic_valid = ef["intrinsics_K_full_valid"].bool().numpy()
        input_h, input_w = ef["image_size_hw"]
        intrinsic_source = "EgoFound3R intrinsics"
    height, width = rgb.shape[1:3]
    if (K.shape != (len(rgb), 3, 3) or intrinsic_valid.shape != frames.shape or not intrinsic_valid.all()
            or min(input_h, input_w) <= 0 or not np.isfinite(K).all()
            or np.any(K[:, [0, 1], [0, 1]] <= 0)
            or not np.allclose(K[:, [0, 1, 2, 2, 2], [1, 0, 0, 1, 2]], [0, 0, 0, 0, 1])):
        raise ValueError("Every source frame needs valid pinhole intrinsics in the EgoFound3R image")
    # EgoFound3R uses a full-frame resize with no crop or translation.
    K[:, 0] *= width / input_w
    K[:, 1] *= height / input_h
    video = load_sample(rgb, dict(K=K, source_frame_ids=frames, fps=fps, size=(width, height)))
    logits = ef["joint_contact_logits"].float().numpy()
    contact_valid = ef["hand_metric_valid_full"].bool().numpy()
    if logits.shape != (len(frames), 2, 21) or contact_valid.shape != (len(frames), 2):
        raise ValueError("EgoFound3R contacts do not match the source frame and hand axes")
    contact_valid = contact_valid & np.isfinite(logits).all(axis=-1)
    contact_candidate = contact_valid & (logits >= 0).any(axis=-1)

    started = time.monotonic()
    prediction = load_model()(video, fit_mano=False)["joint"]
    joints, valid = prediction["joints3d"], prediction["valid"]
    if (not np.array_equal(prediction["source_frame_ids"], frames)
            or joints.shape != (len(frames), 2, 21, 3) or valid.shape != (len(frames), 2)
            or not np.isfinite(joints[valid]).all()):
        raise ValueError("ViDiHand2 did not return valid joints on the original two-hand frame grid")

    args.out.mkdir(parents=True, exist_ok=True)
    with args.video.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    np.savez_compressed(args.out / "prediction.npz", **prediction)
    np.savez_compressed(
        args.out / "hand_observations.npz", video_sha256=digest.hexdigest(),
        source_frames=frames, timestamps_s=timestamps, K=K,
        joints_camera_m=joints[:, :, MANO_TO_OPENPOSE], valid=valid,
        contact_logits=logits, contact_valid=contact_valid, contact_candidate=contact_candidate,
        hand_side=np.array(["left", "right"]), joint_order="openpose",
        hand_source="ViDiHand2", contact_source="EgoFound3R",
    )
    report = dict(
        source_video=str(args.video.resolve()), source_video_sha256=digest.hexdigest(),
        frames=len(frames), valid_frames_by_side=valid.sum(axis=0).tolist(),
        contact_candidate_frames_by_side=contact_candidate.sum(axis=0).tolist(),
        intrinsic_source=intrinsic_source, fit_mano=False,
        seconds=time.monotonic() - started,
    )
    (args.out / "inference_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
