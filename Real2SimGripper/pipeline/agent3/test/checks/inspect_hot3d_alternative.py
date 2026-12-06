"""Inspect a HOT3D Aria clip using native RGB and annotations, before robot retargeting."""
import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np


def inspect(clip, bop_id, out, mano_models=None):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    writer = None
    stream = "214-1"
    with tarfile.open(clip) as archive:
        def read(frame, suffix):
            return archive.extractfile(f"{frame:06d}.{suffix}").read()

        frames = sorted(int(n.split(".")[0]) for n in archive.getnames() if n.endswith(".info.json"))
        times = np.array([json.loads(read(i, "info.json"))["ref_timestamp_ns"] for i in frames])
        if len(frames) < 2 or np.any(np.diff(times) <= 0) or np.any(np.diff(frames) != 1):
            raise ValueError("Expected a continuous clip with increasing capture timestamps")
        fps = 1e9 / np.median(np.diff(times))
        tips = {}
        hand_arrays = {}
        if mano_models is not None:
            import torch
            from data_loaders.mano_layer import MANOHandModel, mano_joint_mapping

            model = MANOHandModel(str(mano_models))
            shape = torch.tensor(json.load(archive.extractfile("__hand_shapes.json__"))["mano"], dtype=torch.float32)
            native = [json.loads(read(frame, "hands.json")) for frame in frames]
            for side in ("left", "right"):
                poses = [record.get(side, {}).get("mano_pose") for record in native]
                valid = np.array([pose is not None for pose in poses], dtype=bool)
                points = np.full((len(frames), len(mano_joint_mapping), 3), np.nan, dtype=np.float32)
                if np.any(valid):
                    joint_angles = torch.tensor([v["thetas"] for v in poses if v], dtype=torch.float32)
                    wrist = torch.tensor([v["wrist_xform"] for v in poses if v], dtype=torch.float32)
                    with torch.no_grad():
                        _, joints = model.forward_kinematics(shape, joint_angles, wrist,
                                                              torch.full((len(wrist),), side == "right"))
                    points[valid] = joints.numpy().reshape(len(wrist), -1, 3)
                hand_arrays["J_" + side] = points
                hand_arrays["mano_valid_" + side] = valid
                tips[side] = points[:, :2]
        identities = set()
        try:
            for i, (frame, ts) in enumerate(zip(frames, times)):
                hands = json.loads(read(frame, "hands.json"))
                cameras = json.loads(read(frame, "cameras.json"))
                objects = json.loads(read(frame, "objects.json")).get(bop_id, [])
                if len(objects) != 1:
                    raise ValueError(f"Expected exactly one instance of BOP {bop_id} at F{frame}")
                obj = objects[0]
                identities.add((obj["object_uid"], obj["object_name"]))
                pos = obj["T_world_from_object"]["translation_xyz"]
                quat = obj["T_world_from_object"]["quaternion_wxyz"]
                if (len(identities) > 1 or not np.isfinite(pos).all()
                        or not np.isclose(np.linalg.norm(quat), 1, atol=1e-4)):
                    raise ValueError(f"Object identity or pose mismatch at F{frame}")
                row = dict(source_frame=frame, timestamp_ns=int(ts), camera_pose="T_world_from_camera" in cameras[stream],
                           left_mano=bool(hands.get("left", {}).get("mano_pose")),
                           right_mano=bool(hands.get("right", {}).get("mano_pose")),
                           x_m=pos[0], y_m=pos[1], z_m=pos[2])
                for key, value in zip(("w", "x", "y", "z"), quat):
                    row[f"object_q{key}"] = value
                cam = cameras[stream].get("T_world_from_camera", {})
                for key, value in zip(("tx_m", "ty_m", "tz_m", "qw", "qx", "qy", "qz"),
                                      cam.get("translation_xyz", [None]*3) + cam.get("quaternion_wxyz", [None]*4)):
                    row["camera_" + key] = value
                for side, points in tips.items():
                    for digit, tip in zip(("thumb", "index"), points[i]):
                        row[f"{side}_{digit}_to_object_origin_mm"] = (
                            float(np.linalg.norm(tip-pos)*1000) if row[f"{side}_mano"] else None)
                rows.append(row)
                rgb = cv2.imdecode(np.frombuffer(read(frame, f"image_{stream}.jpg"), np.uint8), cv2.IMREAD_COLOR)
                if rgb is None:
                    raise ValueError(f"Unreadable RGB at F{frame}")
                box = obj["boxes_amodal"].get(stream)
                if box is not None:
                    x1, y1, x2, y2 = np.rint(box).astype(int)
                    cv2.rectangle(rgb, (x1, y1), (x2, y2), (0, 210, 255), 3)
                h, w = rgb.shape[:2]
                view = cv2.resize(cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE), (h//2, w//2))
                cv2.rectangle(view, (0, 0), (view.shape[1]-1, 32), (22, 22, 22), -1)
                cv2.putText(view, f"F{frame:03d}  {obj['object_name']}  native RGB + object box", (8, 23),
                            cv2.FONT_HERSHEY_SIMPLEX, .63, (255, 255, 255), 1, cv2.LINE_AA)
                if writer is None:
                    writer = cv2.VideoWriter(str(out/"source_review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (view.shape[1], view.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError("Cannot create the source review video")
                writer.write(view)
        finally:
            if writer is not None:
                writer.release()
    with (out/"source_frames.csv").open("w", newline="") as stream_out:
        table = csv.DictWriter(stream_out, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    xyz = np.array([[r[k] for k in ("x_m", "y_m", "z_m")] for r in rows]) * 1000
    uid, name = identities.pop()
    metrics = dict(clip=clip.name, sha256=hashlib.sha256(clip.read_bytes()).hexdigest(), source_frames=len(rows),
                   storage="official RGB and annotations", object_bop_id=bop_id, object_uid=uid, object_name=name,
                   both_mano_rows=sum(r["left_mano"] and r["right_mano"] for r in rows),
                   camera_pose_rows=sum(r["camera_pose"] for r in rows), nominal_fps=float(fps),
                   endpoint_translation_mm=float(np.linalg.norm(xyz[-1]-xyz[0])),
                   first_ten_max_from_first_mm=float(np.linalg.norm(xyz[:10]-xyz[0], axis=1).max()),
                   last_ten_max_from_last_mm=float(np.linalg.norm(xyz[-10:]-xyz[-1], axis=1).max()))
    if hand_arrays:
        np.savez_compressed(out / "official_hand_landmarks.npz", **hand_arrays,
                            src_frames=np.asarray(frames), timestamp_ns=times, clip_sha256=metrics["sha256"],
                            mano_joint_mapping=mano_joint_mapping, coordinate_frame="HOT3D world", units="m")
    (out/"source_summary.json").write_text(json.dumps(metrics, indent=2)+"\n")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clip", type=Path)
    ap.add_argument("bop_id", help="BOP object ID as stored in the clip")
    ap.add_argument("out", type=Path)
    ap.add_argument("--mano-models", type=Path, help="Licensed MANO models for paired same-clip official FK")
    args = ap.parse_args()
    print(json.dumps(inspect(args.clip, args.bop_id, args.out, args.mano_models), indent=2))
