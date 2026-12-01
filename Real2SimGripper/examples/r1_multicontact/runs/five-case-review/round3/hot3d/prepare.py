"""Prepare this calibrated video from the recorded JPEG, camera and timestamp for each row."""
from pathlib import Path
import json
import hashlib
import tarfile
import subprocess

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from projectaria_tools.core import calibration as cal
from projectaria_tools.core.sophus import SE3

OUT = Path(__file__).resolve().parent
TAR = Path("/cto_studio/linzhengan/dataset/hot3d/train_aria/clip-002088.tar")
PRIORS = OUT.parents[2] / "shared-time-20261117/bimanual"
GT_FILE = PRIORS / "clip002088_hand_prior_comparison.npz"
GT_INFO = PRIORS / "clip002088_hand_prior_comparison.json"
FFMPEG = "/home/linzhengan/miniconda3/envs/opentouch/bin/ffmpeg"
CAM = "214-1"
SIZE = 512
VIDEO = OUT / "002088_rgb_rectified.mp4"


def sha(path):
    with open(path, "rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare():
    info = json.loads(GT_INFO.read_text())
    assert sha(TAR) == info["input"]["clip_sha256"]
    gt = np.load(GT_FILE)
    assert np.array_equal(gt["source_frames"], np.arange(150))
    c2w, ts, vis, Kall, boxes = [], [], [], [], []
    gtRaw = np.stack([gt["mano_landmarks_" + s] for s in ("left", "right")], axis=1)
    assert gtRaw.shape == (150, 2, 21, 3) and np.isfinite(gtRaw).all()
    # Raw MANO indices to ordered thumb/index/middle/ring/pinky chains.
    remap = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
    source2upright = np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    encoder = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                                "-pix_fmt", "bgr24", "-s", f"{SIZE}x{SIZE}", "-r", "30", "-i", "-",
                                "-an", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
                                "-movflags", "+faststart", str(VIDEO)], stdin=subprocess.PIPE)
    try:
        with tarfile.open(TAR) as t:
            def read(f, kind):
                return t.extractfile(f"{f:06d}.{kind}").read()
            for f in range(150):
                record = json.loads(read(f, "cameras.json"))[CAM]
                c = record["calibration"]
                assert c["projection_model_type"] == "CameraModelType.FISHEYE624"
                w,h = c["image_width"],c["image_height"]
                src = cal.CameraCalibration(c["label"], cal.CameraModelType.FISHEYE624, c["projection_params"],
                                            SE3(), w, h, None, c["max_solid_angle"], c["serial_number"])
                focal = c["projection_params"][0] * SIZE / w
                dst = cal.get_linear_camera_calibration(SIZE, SIZE, focal)
                u,v = dst.get_principal_point()
                Kall.append([[focal,0,SIZE-1-v],[0,focal,u],[0,0,1]])
                pose = record["T_world_from_camera"]
                T = np.eye(4)
                T[:3,:3] = Rotation.from_quat(np.asarray(pose["quaternion_wxyz"])[[1,2,3,0]]).as_matrix() @ source2upright.T
                T[:3,3] = pose["translation_xyz"]
                c2w.append(T)
                frameinfo = json.loads(read(f,"info.json"))
                assert frameinfo["sequence_id"] == "P0003_743d3087"
                ts.append(frameinfo["image_timestamps_ns"][CAM])
                hands = json.loads(read(f,"hands.json"))
                assert all("mano_pose" in hands[s] for s in ("left","right"))
                vis.append([hands[s]["visibilities_modeled"][CAM] for s in ("left","right")])
                boxes.append([hands[s]["boxes_amodal"].get(CAM) for s in ("left","right")])
                rgb = cv2.imdecode(np.frombuffer(read(f, "image_214-1.jpg"), np.uint8), cv2.IMREAD_COLOR)
                assert rgb.shape[:2] == (h,w)
                rect = cal.distort_by_calibration(rgb, dst, src)
                upright = cv2.rotate(rect, cv2.ROTATE_90_CLOCKWISE)
                encoder.stdin.write(upright.tobytes())
    finally:
        encoder.stdin.close()
        assert encoder.wait() == 0
    np.testing.assert_array_equal(ts, gt["timestamps_ns"])
    Kall = np.asarray(Kall)
    constraints = dict(schema_version="egofound3r.root_intrinsics_input.v1",camera_model="pinhole",
                    coordinate_frame="rgb_camera",video_sha256=sha(VIDEO),image_size_hw=[SIZE,SIZE],
                    source_frame_indices=list(range(150)),K=Kall.tolist(),valid=[True]*150)
    (OUT/"root_K.json").write_text(json.dumps(constraints))
    np.savez_compressed(OUT/"calibration_gt.npz",src_frames=np.arange(150),source_timestamp_ns=ts,
        gt_world=gtRaw[:,:,remap], upright_cam_to_world=c2w, K=Kall, gt_visibility=vis)
    (OUT/"source_identity.json").write_text(json.dumps(dict(source_tar=str(TAR),tar_sha256=sha(TAR),
        archived_gt=str(GT_FILE),archived_gt_sha256=sha(GT_FILE),archived_gt_provenance=str(GT_INFO),
        archived_gt_provenance_sha256=sha(GT_INFO), sequence=frameinfo["sequence_id"], stream=CAM,
        raw_image_size_hw=[h,w], rectified_size_hw=[SIZE,SIZE],camera_model=c["projection_model_type"],
        projection="Per-frame Project Aria FISHEYE624 to pinhole, focal=f_raw*512/raw_width; 90-degree clockwise rotation",
        source_frame_range=[0,149],source_fps=30,visual_rate="one input image per source frame",
        ordered_mano_raw_indices=remap,video_sha256=sha(VIDEO)),indent=2))
    print("Calibrated source and GT ready", flush=True)


if __name__ == "__main__":
    prepare()
