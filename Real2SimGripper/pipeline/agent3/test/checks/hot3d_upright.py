"""Prepare a calibrated upright Aria RGB preview and its camera poses for R1."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

import cv2
import numpy as np
from projectaria_tools.core import calibration as cal
from projectaria_tools.core.sophus import SE3
from scipy.spatial.transform import Rotation


def rigid(pose):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(np.roll(pose["quaternion_wxyz"], -1)).as_matrix()
    t[:3, 3] = pose["translation_xyz"]
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("clip", "package", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--world-landmarks", type=Path, help="Optional official source-world J_left/J_right and src_frames")
    args = ap.parse_args()
    with np.load(args.package / "paired_targets.npz") as z:
        frames, fps, obj = z["src_frames"], float(z["video_fps"]), z["T_world_object"]
    if not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError("RGB stream must start at source frame zero and cover consecutive frames")
    with np.load(args.package / "retarget_debug.npz") as z:
        fixture = z["fixture"]
    joints = {}
    if args.world_landmarks:
        with np.load(args.world_landmarks, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["src_frames"], frames)
            for side in ("left", "right"):
                poses = z["J_" + side]
                if poses.ndim != 3 or poses.shape[0] != len(frames) or poses.shape[2] != 3:
                    raise ValueError(f"{side} MANO points must be frame x joint x world xyz")
                joints[side] = poses
    uid = str(json.loads((args.package / "geometry.source.json").read_text())["provenance"]["source_uid"])
    args.out.mkdir(parents=True, exist_ok=False)
    size = 512
    rotate = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
    cameras, intrinsics, timestamps, residual_px = [], [], [], []
    video = args.out / "upright.mp4"
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size}x{size}",
           "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", str(video)]
    with tarfile.open(args.clip) as tar, subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for i in frames:
            def read(suffix):
                return tar.extractfile(f"{i:06d}.{suffix}").read()

            objects = json.loads(read("objects.json"))
            raw = next(r for items in objects.values() for r in items if str(r["object_uid"]) == uid)
            raw_object = rigid(raw["T_world_from_object"])
            np.testing.assert_allclose(fixture @ raw_object, obj[i], atol=1e-6, rtol=0)
            record = json.loads(read("cameras.json"))["214-1"]
            c = record["calibration"]
            if c["projection_model_type"] != "CameraModelType.FISHEYE624":
                raise ValueError("Expected Aria FISHEYE624 RGB calibration")
            w, h = c["image_width"], c["image_height"]
            src = cal.CameraCalibration(c["label"], cal.CameraModelType.FISHEYE624, c["projection_params"],
                                        SE3(), w, h, None, c["max_solid_angle"], c["serial_number"])
            focal = c["projection_params"][0] * size / w
            dst = cal.get_linear_camera_calibration(size, size, focal)
            u, v = dst.get_principal_point()
            K = np.array([[focal, 0, size-1-v], [0, focal, u], [0, 0, 1.]])
            cam = rigid(record["T_world_from_camera"])
            T = fixture @ cam
            T[:3, :3] = T[:3, :3] @ rotate.T
            # Cross-check rectified native pixels rotated CW vs the upright R1 camera.
            eye = np.linalg.solve(cam, raw_object[:, 3])[:3]
            uv = dst.project_no_checks(eye)
            pt = K @ np.linalg.solve(T, obj[i, :, 3])[:3]
            residual_px.append(np.linalg.norm(pt[:2]/pt[2] - [size-1-uv[1], uv[0]]))
            rgb = cv2.imdecode(np.frombuffer(read("image_214-1.jpg"), np.uint8), cv2.IMREAD_COLOR)
            if rgb.shape[:2] != (h, w):
                raise ValueError("RGB and calibration dimensions disagree")
            upright = cv2.rotate(cal.distort_by_calibration(rgb, dst, src), cv2.ROTATE_90_CLOCKWISE)
            if joints:
                hands = json.loads(read("hands.json"))
                for side, color in (("left", (255, 150, 40)), ("right", (80, 220, 100))):
                    if hands.get(side, {}).get("visibilities_modeled", {}).get("214-1", 0) <= 0:
                        continue
                    points = (joints[side][i] - cam[:3, 3]) @ cam[:3, :3] @ rotate.T
                    for point in points:
                        if not np.isfinite(point).all() or point[2] <= 0:
                            continue
                        uvw = K @ point
                        xy = np.rint(uvw[:2] / uvw[2]).astype(int)
                        if ((0 <= xy) & (xy < size)).all():
                            cv2.circle(upright, tuple(xy), 3, color, -1, cv2.LINE_AA)
                cv2.rectangle(upright, (0, 0), (258, 25), (27, 27, 27), -1)
                cv2.putText(upright, f"F{i:03d}  L: blue  R: green  |  MANO", (5, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, .52, (245, 245, 245), 1, cv2.LINE_AA)
            enc.stdin.write(upright.tobytes())
            intrinsics.append(K)
            cameras.append(T)
            timestamps.append(json.loads(read("info.json"))["image_timestamps_ns"]["214-1"])
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
    if not np.all(np.isfinite(residual_px)) or max(residual_px) > 1e-5:
        raise ValueError("Upright and native pixel projections disagree")
    kwargs = {}
    if np.allclose(intrinsics, intrinsics[0], rtol=0, atol=1e-8):
        K = intrinsics[0]
        kwargs.update(fx=K[0,0], fy=K[1,1], cx=K[0,2], cy=K[1,2], width=size, height=size)
    np.savez_compressed(args.out / "cameras.npz", source_frames=frames,
                        T_world_camera=cameras, valid=np.ones(len(frames), bool),
                        K=intrinsics, timestamp_ns=timestamps, video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                        **kwargs)
    print(json.dumps(dict(frames=len(frames), stream="214-1", rotation="CW90", scale_px=size,
                          object_uid=uid, max_projection_difference_px=float(max(residual_px)))))


if __name__ == "__main__":
    main()
