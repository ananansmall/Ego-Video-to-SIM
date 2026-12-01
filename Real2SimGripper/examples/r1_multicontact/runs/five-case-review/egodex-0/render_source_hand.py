#!/usr/bin/env python3
"""Draw EgoDex source right-hand joints using Apple's official projection convention."""
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

OUT = Path(__file__).resolve().parent
DATA = Path("/cto_studio/linzhengan/dataset/egodex/test/basic_pick_place")
VIDEO = DATA / "0.mp4"
ANNOTATION = DATA / "0.hdf5"
OUTPUT = OUT / "egodex_0_right_hand_source_diagnostic.mp4"
OFFICIAL_README = "https://github.com/apple-aiml-research/ml-egodex"
OFFICIAL_PROJECTOR = "https://github.com/apple-aiml-research/ml-egodex/blob/main/visualize_2d.py"

FINGERS = {
    "little": ["rightLittleFingerMetacarpal", "rightLittleFingerKnuckle", "rightLittleFingerIntermediateBase", "rightLittleFingerIntermediateTip", "rightLittleFingerTip"],
    "ring": ["rightRingFingerMetacarpal", "rightRingFingerKnuckle", "rightRingFingerIntermediateBase", "rightRingFingerIntermediateTip", "rightRingFingerTip"],
    "middle": ["rightMiddleFingerMetacarpal", "rightMiddleFingerKnuckle", "rightMiddleFingerIntermediateBase", "rightMiddleFingerIntermediateTip", "rightMiddleFingerTip"],
    "index": ["rightIndexFingerMetacarpal", "rightIndexFingerKnuckle", "rightIndexFingerIntermediateBase", "rightIndexFingerIntermediateTip", "rightIndexFingerTip"],
    "thumb": ["rightThumbKnuckle", "rightThumbIntermediateBase", "rightThumbIntermediateTip", "rightThumbTip"],
}
JOINTS = ["rightForearm", "rightHand"] + [joint for chain in FINGERS.values() for joint in chain]
RGB = {"little": (0, 152, 191), "ring": (173, 255, 47), "middle": (230, 245, 250), "index": (255, 99, 71), "thumb": (238, 130, 238)}
BGR = {name: color[::-1] for name, color in RGB.items()}
BGR["forearm"] = RGB["middle"][::-1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    with h5py.File(ANNOTATION, "r") as data:
        frame_count = len(data["transforms/camera"])
        intrinsics = data["camera/intrinsic"][:].astype(np.float64)
        camera_world = data["transforms/camera"][:].astype(np.float64)
        world_joints = np.stack([data[f"transforms/{joint}"][:] for joint in JOINTS], axis=1).astype(np.float64)
        confidence = np.stack([data[f"confidences/{joint}"][:] for joint in JOINTS], axis=1).astype(np.float64)
        description = str(data.attrs.get("llm_description", ""))
        task = str(data.attrs.get("task", ""))
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {VIDEO}")
    video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_count != video_frames:
        raise ValueError(f"HDF5/video frame mismatch: {frame_count} vs {video_frames}")
    if not np.isfinite(intrinsics).all() or not np.isfinite(camera_world).all() or not np.isfinite(world_joints).all():
        raise ValueError("Non-finite camera or joint transforms")
    if np.any(confidence < 0) or np.any(confidence > 1):
        raise ValueError("Confidence values are outside [0, 1]")

    # Official convention: transforms are in the ARKit origin; invert T_world_camera before projection.
    camera_from_world = np.linalg.inv(camera_world)
    camera_joints = camera_from_world[:, None] @ world_joints
    camera_points = camera_joints[:, :, :3, 3]
    camera_depth = camera_points[:, :, 2]
    distortion = np.zeros(5, dtype=np.float64)
    all_uv = np.zeros((frame_count, len(JOINTS), 2), dtype=np.float64)
    for frame in range(frame_count):
        projected, _ = cv2.projectPoints(camera_points[frame].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), intrinsics, distortion)
        all_uv[frame] = projected.reshape(-1, 2)
    in_view = ((all_uv[:, :, 0] >= 0) & (all_uv[:, :, 0] < width) &
               (all_uv[:, :, 1] >= 0) & (all_uv[:, :, 1] < height) &
               (camera_depth > 0) & (confidence > 0))
    confidence_stats = {}
    for index, joint in enumerate(JOINTS):
        values = confidence[:, index]
        confidence_stats[joint] = {
            "positive_frames": int(np.count_nonzero(values > 0)),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p10": float(np.percentile(values, 10)),
            "zeros": int(np.count_nonzero(values == 0)),
        }

    camera_rot = camera_world[:, :3, :3]
    camera_rotation_error = float(np.max(np.abs(np.swapaxes(camera_rot, 1, 2) @ camera_rot - np.eye(3))))
    writer = cv2.VideoWriter(str(OUTPUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("OpenCV could not open the MP4 writer")
    visibility = []
    decoded = 0
    finger_names = list(FINGERS)
    root_index = JOINTS.index("rightHand")
    forearm_index = JOINTS.index("rightForearm")
    for frame_id in range(frame_count):
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f"Video ended before HDF5 row {frame_id}")
        visible = in_view[frame_id]
        valid_conf = confidence[frame_id] > 0
        positive_depth = camera_depth[frame_id] > 0
        visibility.append(int(visible.sum()))
        for finger in finger_names:
            chain = ["rightHand"] + FINGERS[finger]
            indices = [JOINTS.index(joint) for joint in chain]
            for first, second in zip(indices, indices[1:]):
                if valid_conf[first] and valid_conf[second] and positive_depth[first] and positive_depth[second]:
                    p1 = tuple(np.rint(all_uv[frame_id, first]).astype(int))
                    p2 = tuple(np.rint(all_uv[frame_id, second]).astype(int))
                    cv2.line(image, p1, p2, BGR[finger], 4, cv2.LINE_AA)
            for index in indices[1:]:
                if visible[index]:
                    point = tuple(np.rint(all_uv[frame_id, index]).astype(int))
                    cv2.circle(image, point, 7, BGR[finger], -1, cv2.LINE_AA)
        if valid_conf[forearm_index] and valid_conf[root_index] and positive_depth[forearm_index] and positive_depth[root_index]:
            p1 = tuple(np.rint(all_uv[frame_id, forearm_index]).astype(int))
            p2 = tuple(np.rint(all_uv[frame_id, root_index]).astype(int))
            cv2.line(image, p1, p2, BGR["forearm"], 5, cv2.LINE_AA)
            for index in (forearm_index, root_index):
                if visible[index]:
                    cv2.circle(image, tuple(np.rint(all_uv[frame_id, index]).astype(int)), 8, BGR["forearm"], -1, cv2.LINE_AA)
        cv2.rectangle(image, (0, height - 54), (width, height), (18, 20, 24), -1)
        cv2.putText(image, f"EGODEX SOURCE HAND (RIGHT) | NO R1 PHYSICS | F{frame_id:03d}/{frame_count - 1}",
                    (24, height - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.putText(image, f"visible joints: {int(visible.sum())}/{len(JOINTS)} | rightHand conf: {confidence[frame_id, root_index]:.2f}",
                    (width - 680, height - 25), cv2.FONT_HERSHEY_SIMPLEX, .75, (210, 220, 230), 2, cv2.LINE_AA)
        writer.write(image)
        decoded += 1
    cap.release()
    writer.release()

    report = {
        "task": task,
        "description": description,
        "source_video": str(VIDEO),
        "source_video_sha256": sha256(VIDEO),
        "hdf5": str(ANNOTATION),
        "hdf5_sha256": sha256(ANNOTATION),
        "output_mp4": str(OUTPUT),
        "output_mode": "source RGB with right-hand source annotation overlay; no robot and no physics",
        "video": {"frames": video_frames, "decoded_frames": decoded, "fps": fps, "width": width, "height": height},
        "hdf5_frames": frame_count,
        "synchronization": {"video_hdf5_rows_match": video_frames == frame_count, "fps_assumption": "30 Hz; official EgoDex README says row 0 maps to video frame 0 and N=30*T"},
        "official_projection": {
            "source": OFFICIAL_README,
            "example_code": OFFICIAL_PROJECTOR,
            "world_frame": "ARKit origin frame",
            "camera_transform": "camera_from_world = inverse(transforms/camera); camera_from_world @ transforms/joint",
            "intrinsics": intrinsics.tolist(),
            "distortion": "zero coefficients as in official visualize_2d.py",
            "confidence_visibility_rule": "draw only confidence > 0; official README defines zero as occluded or not detected",
            "camera_rotation_orthogonality_max_error": camera_rotation_error,
            "rgb_projection_caveat": "Official README notes synthesized RGB may not exactly match projected 3D joints because of multi-camera perspective differences.",
        },
        "joints": JOINTS,
        "confidence": confidence_stats,
        "projected_visibility": {"min_per_frame": int(np.min(visibility)), "median_per_frame": float(np.median(visibility)), "max_per_frame": int(np.max(visibility)), "visible_per_frame": visibility},
        "limitations": ["Source tracking diagnostic only; this output is not an R1 retarget or physics result."],
    }
    (OUT / "projection_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(OUTPUT), "frames": decoded, "fps": fps, "size": [width, height], "visible_min_median_max": [int(np.min(visibility)), float(np.median(visibility)), int(np.max(visibility))], "audit": str(OUT / "projection_audit.json")}, indent=2))


if __name__ == "__main__":
    main()
