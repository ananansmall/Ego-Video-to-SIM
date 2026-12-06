"""Compare the 48-frame HOT3D 002088 hand handoff to official decoded MANO landmarks.

This is a CPU-only data check; it does not run either model or align predictions.
"""
import argparse
import csv
import hashlib
import json
import shlex
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "pipeline/agent2/hand"))
from run_vidihand2 import MANO_TO_OPENPOSE

GT_ORDER = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
REFERENCE_SOURCE = "HOT3D official MANOHandModel.forward_kinematics (joint_mapper=None)"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_path(path):
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def decoded_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"cannot decode video: {path}")
    return frames, fps


def identify_source_frames(clip, source):
    mapping, best_mae, second_mae = [], [], []
    for frame in clip:
        errors = np.asarray(
            [cv2.absdiff(frame, candidate).mean() for candidate in source], dtype=float
        )
        order = np.argsort(errors, kind="stable")
        mapping.append(int(order[0]))
        best_mae.append(float(errors[order[0]]))
        second_mae.append(float(errors[order[1]]))
    mapping = np.asarray(mapping, dtype=np.int64)
    if not np.array_equal(mapping, np.arange(48)):
        raise ValueError(f"48-frame clip does not map to official source frames 0..47: {mapping.tolist()}")
    if np.any(np.asarray(second_mae) <= np.asarray(best_mae)):
        raise ValueError("ambiguous best pixel match in official source frames")
    return mapping, np.asarray(best_mae), np.asarray(second_mae)


def stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, .95)),
        "max": float(values.max()),
    }


def project(K, points):
    homogeneous = np.einsum("fij,fhkj->fhki", K, points)
    positive = np.isfinite(homogeneous).all(axis=-1) & (homogeneous[..., 2] > 0)
    uv = np.full(homogeneous.shape[:-1] + (2,), np.nan)
    uv[positive] = homogeneous[..., :2][positive] / homogeneous[..., 2, None][positive]
    return uv, positive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="48-frame hand source video")
    parser.add_argument("--gt-video", type=Path, required=True, help="official 150-frame rectified source")
    parser.add_argument("--calibration", type=Path, required=True, help="calibration_gt.npz")
    parser.add_argument("--run", type=Path, required=True, help="run containing ef3r/ and vidihand2/")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-out", type=Path, help="optional same-source camera-frame GT NPZ")
    args = parser.parse_args()

    video_sha = sha256(args.video)
    gt_video_sha = sha256(args.gt_video)
    calibration_sha = sha256(args.calibration)
    run = args.run
    ef_path = run / "ef3r/inference_output.pt"
    obs_path = run / "vidihand2/hand_observations.npz"
    pred_path = run / "vidihand2/prediction.npz"
    ef_receipt_path = run / ".pipeline/ef3r.identity.json"
    hand_receipt_path = run / ".pipeline/vidihand2.identity.json"
    ef_receipt = json.loads(ef_receipt_path.read_text())
    hand_receipt = json.loads(hand_receipt_path.read_text())
    if (ef_receipt.get("stage") != "ef3r"
            or ef_receipt["inputs"]["video"].get("sha256") != video_sha
            or ef_receipt["outputs"]["inference_output.pt"].get("sha256") != sha256(ef_path)):
        raise ValueError("EgoFound3R run is not bound to the supplied 48-frame source")
    if (hand_receipt.get("stage") != "vidihand2"
            or hand_receipt["inputs"]["video"].get("sha256") != video_sha
            or hand_receipt["inputs"]["ef3r"].get("sha256") != sha256(ef_path)
            or hand_receipt["outputs"]["hand_observations.npz"].get("sha256") != sha256(obs_path)
            or hand_receipt["outputs"]["prediction.npz"].get("sha256") != sha256(pred_path)):
        raise ValueError("ViDiHand2 run receipt does not match the supplied source and outputs")
    if MANO_TO_OPENPOSE != GT_ORDER:
        raise ValueError("Agent2 MANO-to-OpenPose order differs from the HOT3D GT mapper")

    with np.load(obs_path, allow_pickle=False) as z:
        obs = {key: z[key] for key in z.files}
    with np.load(pred_path, allow_pickle=False) as z:
        prediction = {key: z[key] for key in z.files}
    with np.load(args.calibration, allow_pickle=False) as z:
        calibration = {key: z[key] for key in z.files}
    root_K_path = args.calibration.parent / "root_K.json"
    root_K = json.loads(root_K_path.read_text())
    if root_K.get("video_sha256") != gt_video_sha or root_K.get("source_frame_indices") != list(range(150)):
        raise ValueError("official root intrinsics are not bound to the 150-frame source video")
    if not np.allclose(np.asarray(root_K["K"]), calibration["K"], rtol=0, atol=1e-8):
        raise ValueError("root_K.json differs from calibration_gt.npz intrinsics")

    frames = np.asarray(obs["source_frames"])
    if (frames.shape != (48,) or not np.array_equal(frames, np.arange(48))
            or not np.array_equal(prediction["source_frame_ids"], frames)):
        raise ValueError("observations and native prediction must cover local frames 0..47")
    if (not np.array_equal(obs["hand_side"], ["left", "right"])
            or obs["joint_order"].item() != "openpose"
            or obs["hand_source"].item() != "ViDiHand2"):
        raise ValueError("unexpected observation hand side, order or source")
    if (obs["joints_camera_m"].shape != (48, 2, 21, 3)
            or obs["valid"].shape != (48, 2)
            or prediction["joints3d"].shape != (48, 2, 21, 3)
            or prediction["valid"].shape != (48, 2)):
        raise ValueError("invalid 48-frame two-hand joint layout")
    if not np.array_equal(obs["valid"], prediction["valid"]):
        raise ValueError("native and joined hand validity differs")
    native_openpose = prediction["joints3d"][:, :, MANO_TO_OPENPOSE]
    if not np.array_equal(obs["joints_camera_m"], native_openpose, equal_nan=True):
        raise ValueError("joined hand coordinates differ from the native MANO prediction")
    if not np.isfinite(obs["joints_camera_m"][obs["valid"]]).all():
        raise ValueError("valid hand coordinates contain non-finite values")

    clip_frames, clip_fps = decoded_frames(args.video)
    source_frames, source_fps = decoded_frames(args.gt_video)
    if (len(clip_frames) != 48 or len(source_frames) != 150
            or clip_frames[0].shape != (512, 512, 3)
            or source_frames[0].shape != clip_frames[0].shape
            or clip_fps <= 0 or source_fps <= 0):
        raise ValueError("expected 48-frame and 150-frame 512x512 videos")
    source_ids, best_mae, second_mae = identify_source_frames(clip_frames, source_frames)
    source_times = np.asarray(calibration["source_timestamp_ns"])[source_ids]
    obs_times = np.asarray(obs["timestamps_s"], dtype=float)
    time_error = np.abs((source_times - source_times[0]) * 1e-9 - obs_times)
    if obs_times.shape != (48,) or not np.isfinite(obs_times).all() or np.any(np.diff(obs_times) <= 0):
        raise ValueError("observation timestamps are not strictly increasing")
    if float(time_error.max()) > .001:
        raise ValueError(f"source timestamp correspondence exceeds 1 ms: {time_error.max():.6f} s")

    K = np.asarray(calibration["K"], dtype=float)[source_ids]
    c2w = np.asarray(calibration["upright_cam_to_world"], dtype=float)[source_ids]
    gt_world = np.asarray(calibration["gt_world"], dtype=float)[source_ids]
    gt_camera = np.einsum("fij,fhkj->fhki", np.linalg.inv(c2w)[:, :3, :3], gt_world)
    w2c = np.linalg.inv(c2w)
    gt_camera += w2c[:, None, None, :3, 3]
    gt_visibility = np.asarray(calibration["gt_visibility"], dtype=float)[source_ids] > 0
    pred_camera = np.asarray(obs["joints_camera_m"], dtype=float)
    gt_uv, gt_projectable = project(K, gt_camera)
    pred_uv, pred_projectable = project(K, pred_camera)
    in_view = (gt_projectable & (gt_uv[..., 0] >= 0) & (gt_uv[..., 0] < 512)
               & (gt_uv[..., 1] >= 0) & (gt_uv[..., 1] < 512))
    visible = gt_visibility & in_view.any(axis=-1)
    common = visible & np.asarray(obs["valid"], dtype=bool)
    error = np.linalg.norm(pred_camera - gt_camera, axis=-1)
    relative_error = np.linalg.norm(
        (pred_camera - pred_camera[:, :, :1]) - (gt_camera - gt_camera[:, :, :1]), axis=-1
    )
    reprojection = np.linalg.norm(pred_uv - gt_uv, axis=-1)
    reprojection_support = common[..., None] & in_view & pred_projectable

    rows = []
    side_summary = {}
    for side_index, side in enumerate(("left", "right")):
        mask = common[:, side_index]
        frame_mpjpe = error[:, side_index].mean(axis=-1) * 1000
        frame_relative = relative_error[:, side_index].mean(axis=-1) * 1000
        wrist = error[:, side_index, 0] * 1000
        all_joints = error[:, side_index][mask].reshape(-1) * 1000
        visible_joints = reprojection_support[:, side_index]
        reproj_values = reprojection[:, side_index][visible_joints]
        side_summary[side] = {
            "observed_valid_frames": int(np.asarray(obs["valid"])[:, side_index].sum()),
            "gt_visible_and_observed_frames": int(mask.sum()),
            "gt_in_view_joint_observations": int(in_view[:, side_index].sum()),
            "mpjpe21_frame_mm": stats(frame_mpjpe[mask]),
            "annotated_joint_error_mm": stats(all_joints),
            "wrist_error_mm": stats(wrist[mask]),
            "root_relative_mpjpe21_frame_mm": stats(frame_relative[mask]),
            "reprojection_error_gt_K_px": stats(reproj_values),
        }
        for frame in range(48):
            joint_mask = reprojection_support[frame, side_index]
            rows.append({
                "observed_frame": frame,
                "official_source_frame": int(source_ids[frame]),
                "source_timestamp_ns": int(source_times[frame]),
                "observed_timestamp_s": float(obs_times[frame]),
                "frame_match_mae": float(best_mae[frame]),
                "frame_match_second_mae": float(second_mae[frame]),
                "hand_side": side,
                "gt_visible": bool(visible[frame, side_index]),
                "observed_valid": bool(obs["valid"][frame, side_index]),
                "gt_in_view_joints": int(in_view[frame, side_index].sum()),
                "mpjpe21_frame_mm": float(frame_mpjpe[frame]) if mask[frame] else None,
                "wrist_error_mm": float(wrist[frame]) if mask[frame] else None,
                "root_relative_mpjpe21_frame_mm": float(frame_relative[frame]) if mask[frame] else None,
                "reprojection_mean_gt_K_px": float(reprojection[frame, side_index][joint_mask].mean())
                if joint_mask.any() else None,
                "mean_annotated_joint_error_mm": float(error[frame, side_index].mean() * 1000)
                if mask[frame] else None,
            })

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "per_frame.csv"
    fields = list(rows[0])
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    reference_path = None
    if args.reference_out:
        reference_path = args.reference_out
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            reference_path,
            video_sha256=video_sha,
            source_frames=frames.astype(np.int64),
            hand_side=np.array(["left", "right"]),
            joint_order="openpose",
            joints_camera_m=gt_camera.astype(np.float32),
            valid=visible.astype(bool),
            reference_source=REFERENCE_SOURCE,
        )

    ef_checkpoint_path = None
    ef_log = run / "ef3r.log"
    if ef_log.is_file():
        for line in ef_log.read_text(errors="replace").splitlines():
            if line.startswith("$ ") and "--checkpoint " in line:
                tokens = shlex.split(line[2:])
                if "--checkpoint" in tokens:
                    ef_checkpoint_path = Path(tokens[tokens.index("--checkpoint") + 1]).name
    hand_inputs = hand_receipt.get("inputs", {})
    vdm = hand_inputs.get("checkpoints/vidihand_v2/vdm.safetensors", {})
    run_label = f"{run.parent.parent.name}/{run.parent.name}/{run.name}"
    report = {
        "schema_version": "hot3d_002088_hand_gt_comparison.v1",
        "status": "measured",
        "numerical_acceptance": {"performed": False, "checked_by": "handoff_checks.py"},
        "artifact_run": run_label,
        "model_inference_run": False,
        "alignment_or_fitting": False,
        "inputs": {
            "video": {"path": args.video.name, "sha256": video_sha, "frames": len(clip_frames), "fps": clip_fps},
            "official_source_video": {"path": label_path(args.gt_video), "sha256": gt_video_sha, "frames": len(source_frames), "fps": source_fps},
            "calibration_gt": {"path": label_path(args.calibration), "sha256": calibration_sha},
            "root_intrinsics": {"path": label_path(root_K_path), "sha256": sha256(root_K_path)},
            "ef3r_output": {"path": "ef3r/inference_output.pt", "sha256": sha256(ef_path), "identity": ef_receipt["identity"]},
            "ef3r_checkpoint": {
                "path": ef_checkpoint_path,
                "sha256": ef_receipt["inputs"]["checkpoint"].get("sha256"),
                "size_bytes": ef_receipt["inputs"]["checkpoint"].get("size"),
            },
            "vidihand_prediction": {"path": "vidihand2/prediction.npz", "sha256": sha256(pred_path)},
            "vidihand_observations": {"path": "vidihand2/hand_observations.npz", "sha256": sha256(obs_path)},
            "vidihand_checkpoint_identity": {
                "file": "checkpoints/vidihand_v2/vdm.safetensors",
                "kind": vdm.get("kind"),
                "size_bytes": vdm.get("size"),
                "mtime_ns": vdm.get("mtime_ns"),
                "sha256": vdm.get("sha256"),
            },
            "annotation_archive": {
                "source": "HOT3D clip-002088.tar / official MANOHandModel.forward_kinematics",
                "clip_sha256": "3beb3b6892b9735d81ea68fa468abf575bbfbea99873d7f22c637e0c4b9a31e5",
                "decoded_prior_sha256": "92385a134534ed71a8730af5129304467e23ee1bc84d4a731906197019386056",
                "provenance_json_sha256": "4687fb5743ebf4197ae70f2ac7164f79c4858901b42fabef0900b5caebaf0ef9",
            },
        },
        "source_frame_identification": {
            "map": source_ids.tolist(),
            "unique_monotonic": True,
            "best_pixel_mae_min_max": [float(best_mae.min()), float(best_mae.max())],
            "second_best_pixel_mae_min_max": [float(second_mae.min()), float(second_mae.max())],
            "max_timestamp_delta_s": float(time_error.max()),
        },
        "coordinate_contract": {
            "reference_source": REFERENCE_SOURCE,
            "gt_order": "HOT3D raw MANO landmarks reordered to thumb/index/middle/ring/little OpenPose chains",
            "joint_map": list(GT_ORDER),
            "gt_transform": "inverse of per-frame upright_cam_to_world applied to gt_world",
            "prediction_frame": "ViDiHand2 camera-frame metres",
            "projection_intrinsics": "official per-frame calibration_gt K; observation K comes from same-video EgoFound3R",
            "visibility_rule": "gt_visibility > 0 and at least one GT joint projects in front of and inside 512x512",
            "reference_source_file": "HOT3D official MANOHandModel.forward_kinematics (joint_mapper=None)",
        },
        "coverage": {
            "frames": 48,
            "source_frame_range": [int(source_ids[0]), int(source_ids[-1])],
            "valid_by_side": np.asarray(obs["valid"]).sum(axis=0).tolist(),
            "gt_visible_and_observed_by_side": [int(common[:, i].sum()) for i in range(2)],
        },
        "metrics_by_side": side_summary,
        "limitations": [
            "This compares hand landmarks in the source camera frame; it is not HOT3D-to-R1 world registration.",
            "HOT3D MANO landmarks are a decoded pose prior, not hand-object contact ground truth.",
        ],
        "outputs": {
            "per_frame_csv": label_path(csv_path),
            "official_reference_npz": label_path(reference_path) if reference_path else None,
            "official_reference_sha256": sha256(reference_path) if reference_path else None,
        },
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
