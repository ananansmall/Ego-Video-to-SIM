import argparse
import json
import os
import pickle
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.environ["AGILE_ROOT"])
from optimization.data.result_bundle import pack_result


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mano-path", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--init", required=True)
    parser.add_argument("--rgb", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--input-fps", type=float, required=True, help="Rate of the prepared RGB sequence")
    parser.add_argument("--label", default="4dhof")
    args = parser.parse_args()

    pred = load_pkl(args.pred)
    if not np.isfinite(args.input_fps) or args.input_fps <= 0:
        parser.error("--input-fps must be positive")
    if os.path.exists(args.out) or os.path.exists(args.out + "_aligned"):
        raise FileExistsError(args.out)
    mesh = load_pkl(os.path.join(args.init, "mesh.pkl"))["mesh"]
    k_norm = load_pkl(os.path.join(args.init, "intrinsics.pkl"))["intrinsics"].astype(np.float64)
    files = sorted(os.listdir(args.rgb))
    first = cv2.imread(os.path.join(args.rgb, files[0]))
    height, width = first.shape[:2]
    n = len(files)
    pose = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    pose[:, :3, :3] = np.asarray(pred["pred_obj_rot"], dtype=np.float32).reshape(n, 3, 3)
    pose[:, :3, 3] = np.asarray(pred["pred_obj_trans"], dtype=np.float32).reshape(n, 3)
    if not np.isfinite(pose).all():
        raise ValueError("4D-HOF prediction has invalid object poses")

    rgb = np.stack([
        cv2.cvtColor(cv2.imread(os.path.join(args.rgb, f)), cv2.COLOR_BGR2RGB)
        for f in files
    ]).astype(np.float32)
    rgbd = np.concatenate([rgb, np.zeros((n, height, width, 1), dtype=np.float32)], axis=-1)

    g = torch.from_numpy(np.asarray(pred["pred_global_orient"], dtype=np.float32))
    h = torch.from_numpy(np.asarray(pred["pred_hand_pose"], dtype=np.float32))
    b = torch.from_numpy(np.asarray(pred["pred_betas"], dtype=np.float32))
    t = torch.from_numpy(np.asarray(pred["pred_hand_trans"], dtype=np.float32)).reshape(-1, 1, 3)
    from hof.model.mano_wrapper import MANO
    mano = MANO(model_path=args.mano_path,
                is_rhand=True, use_pca=False, flat_hand_mean=False)
    with torch.no_grad():
        out = mano(global_orient=g, hand_pose=h, betas=b, pose2rot=False)
        verts = (out.vertices + t).numpy().astype(np.float32)
        joints = (out.joints + t).numpy().astype(np.float32)

    aligned = args.out + "_aligned"
    os.makedirs(aligned, exist_ok=True)
    np.savez(os.path.join(aligned, "camera_data.npz"),
             intrinsic=k_norm[0] * np.asarray([[width], [height], [1.0]]),
             rgbd=rgbd,
             prediction_frame_ids=np.arange(n, dtype=np.int64),
             cam_c2w=np.tile(np.eye(4, dtype=np.float32), (n, 1, 1)),
             timestamp_source="local-window-fps")
    np.savez(os.path.join(aligned, "optimized_mano_verts.npz"), mano_verts=verts[:, None])
    np.savez(os.path.join(aligned, "optimized_mano_joints.npz"), mano_joints=joints[:, None])
    np.savez(os.path.join(aligned, "mano_faces.npz"), mano_faces=mano.faces.astype(np.int64))
    np.savez(os.path.join(aligned, "object_poses.npz"), object_poses_in_cam=pose, object_scale=np.array([1.0], dtype=np.float32))
    mesh.export(os.path.join(aligned, "object_mesh.obj"))
    with open(os.path.join(aligned, "export_metadata.json"), "w") as f:
        json.dump({"schema_version": 1, "coordinates": "opencv-camera-metres",
                   "object_scale_baked": True, "handedness": "right"}, f)

    pack_result(aligned, args.out, source_fps=args.input_fps, source_fps_provenance="prepared-window-fps",
                handedness="right", label=args.label)
    print(f"WROTE {args.out} from {n} frames")


if __name__ == "__main__":
    main()
