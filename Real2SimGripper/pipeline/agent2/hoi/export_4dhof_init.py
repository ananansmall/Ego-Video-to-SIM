import argparse
import os
import pickle

import cv2
import numpy as np
import smplx
import torch
import trimesh
from trimesh.proximity import closest_point


def save_pkl(path, data):
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=4)


def load_npz(path, key):
    return np.load(path, allow_pickle=False)[key]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned", required=True)
    parser.add_argument("--rgb-dir", required=True)
    parser.add_argument("--object-mask-dir", required=True)
    parser.add_argument("--hand-mask-dir", required=True)
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--cam-k", required=True)
    parser.add_argument("--init-root", required=True)
    parser.add_argument("--ho3d-root", required=True)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--contact-threshold", type=float, default=0.015)
    parser.add_argument("--mano-path", required=True)
    args = parser.parse_args()

    seq_init = os.path.join(args.init_root, args.seq)
    seq_rgb = os.path.join(args.ho3d_root, "train", args.seq, "rgb")
    os.makedirs(seq_init, exist_ok=True)
    os.makedirs(seq_rgb, exist_ok=True)

    cam = np.load(os.path.join(args.aligned, "camera_data.npz"), allow_pickle=False)
    frame_ids = cam["prediction_frame_ids"].astype(int)
    t = len(frame_ids)

    global_orient = load_npz(os.path.join(args.aligned, "mano_global_orient.npz"), "mano_global_orient")
    hand_pose = load_npz(os.path.join(args.aligned, "mano_hand_pose.npz"), "mano_hand_pose")
    betas = load_npz(os.path.join(args.aligned, "mano_betas.npz"), "mano_betas")
    transforms = np.load(os.path.join(args.aligned, "mano_transforms.npz"), allow_pickle=False)
    trans = transforms["translations"].astype(np.float32)
    pose = load_npz(os.path.join(args.aligned, "object_poses.npz"), "object_poses_in_cam").astype(np.float32)
    verts = load_npz(os.path.join(args.aligned, "optimized_mano_verts.npz"), "mano_verts")[:, 0]

    if global_orient.ndim == 5:
        global_orient = global_orient[:, 0]
    elif global_orient.ndim == 4:
        global_orient = global_orient[:, 0]
    if hand_pose.ndim == 5:
        hand_pose = hand_pose[:, 0]
    if betas.ndim == 3:
        betas = betas[:, 0]

    assert global_orient.shape == (t, 1, 3, 3), global_orient.shape
    assert hand_pose.shape == (t, 15, 3, 3), hand_pose.shape
    assert betas.shape == (t, 10), betas.shape
    assert trans.shape == (t, 3), trans.shape
    assert pose.shape == (t, 4, 4), pose.shape
    assert verts.shape == (t, 778, 3), verts.shape

    mano = smplx.MANOLayer(
        model_path=args.mano_path,
        is_rhand=True,
        use_pca=False,
        flat_hand_mean=False,
    )
    with torch.no_grad():
        raw = mano(
            global_orient=torch.from_numpy(global_orient),
            hand_pose=torch.from_numpy(hand_pose),
            betas=torch.from_numpy(betas),
            pose2rot=False,
        ).vertices.numpy()
    trans = (verts - raw).mean(axis=1).astype(np.float32)

    native_k = np.loadtxt(args.cam_k, dtype=np.float64).reshape(3, 3)
    first_rgb = cv2.imread(os.path.join(args.rgb_dir, f"{frame_ids[0]:05d}.jpg"))
    if first_rgb is None:
        raise FileNotFoundError(f"RGB missing for frame {frame_ids[0]}")
    h, w = first_rgb.shape[:2]
    k = native_k.copy()
    k[0] /= w
    k[1] /= h
    k = np.tile(k[None], (t, 1, 1))

    mask = np.zeros((t, h, w), dtype=np.uint8)
    for i, fid in enumerate(frame_ids):
        obj = cv2.imread(os.path.join(args.object_mask_dir, f"{fid:05d}.png"), cv2.IMREAD_GRAYSCALE)
        hand = cv2.imread(os.path.join(args.hand_mask_dir, f"{fid:05d}.png"), cv2.IMREAD_GRAYSCALE)
        if obj is None or hand is None:
            raise FileNotFoundError(f"mask missing for frame {fid}")
        obj = cv2.resize(obj, (w, h), interpolation=cv2.INTER_NEAREST)
        hand = cv2.resize(hand, (w, h), interpolation=cv2.INTER_NEAREST)
        mask[i][obj > 127] = 1
        mask[i][hand > 127] = 255

    for i, fid in enumerate(frame_ids):
        src = os.path.join(args.rgb_dir, f"{fid:05d}.jpg")
        dst = os.path.join(seq_rgb, f"{i:05d}.jpg")
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)

    mesh = trimesh.load(args.mesh, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"expected Trimesh, got {type(mesh)}")
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()

    contact = np.zeros((t, 778), dtype=bool)
    for i in range(t):
        transformed = mesh.copy()
        transformed.apply_transform(pose[i])
        _, dist, _ = closest_point(transformed, verts[i])
        contact[i] = dist < args.contact_threshold

    save_pkl(os.path.join(seq_init, "hand.pkl"), {
        "global_orient": global_orient.astype(np.float32),
        "hand_pose": hand_pose.astype(np.float32),
        "betas": betas.astype(np.float32),
        "trans": trans[:, None].astype(np.float32),
    })
    save_pkl(os.path.join(seq_init, "mesh.pkl"), {"mesh": mesh})
    save_pkl(os.path.join(seq_init, "pose.pkl"), {"pose": pose})
    save_pkl(os.path.join(seq_init, "mask.pkl"), {"mask": mask})
    save_pkl(os.path.join(seq_init, "contact.pkl"), {"contact": contact})
    save_pkl(os.path.join(seq_init, "intrinsics.pkl"), {"intrinsics": k})

    print(f"WROTE {seq_init} and {seq_rgb}")
    print(f"frames={t}, contact_rate={contact.mean():.3f}, object_faces={len(mesh.faces)}")


if __name__ == "__main__":
    main()
