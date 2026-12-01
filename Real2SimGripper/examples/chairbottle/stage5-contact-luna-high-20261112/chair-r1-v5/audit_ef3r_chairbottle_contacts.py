"""Audit source-indexed EgoFound3R right hand proximity to a tracked bottle."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


def image_signature(image):
    return cv2.resize(image, (64, 96), interpolation=cv2.INTER_AREA).astype(np.float32)


def signed_mask_distance(mask):
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return outside - inside


def intervals(flags, source_ids):
    edges = np.diff(np.r_[False, flags, False].astype(int))
    return [[int(source_ids[a]), int(source_ids[b - 1])]
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ef3r", "agile", "video", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.ef3r / "meta.json").read_text())
    canvas_h, canvas_w = metadata["camera"]["image_size_hw"]
    right = metadata["hands"]["side_index"]["1"]
    if right != "right":
        raise ValueError("Unexpected EgoFound3R handedness mapping")
    uv = np.load(args.ef3r / "hands/joint_uv.npy")[:, 1]
    uv_valid = np.load(args.ef3r / "hands/joint_uv_valid.npy")[:, 1]
    valid = np.load(args.ef3r / "hands/valid.npy")[:, 1]
    xyz = np.load(args.ef3r / "hands/joint_xyz_cam.npy")[:, 1]
    anchors = {frame: i for i, frame in enumerate(metadata["camera"]["anchors"])}
    depths = np.load(args.ef3r / "camera/depth_metric_global.npy", mmap_mode="r")
    depth_intrinsics = np.load(args.ef3r / "camera/K_global.npy")
    hand_intrinsics = np.load(args.ef3r / "camera/K_full.npy")
    rgb = sorted((args.agile / "seq/rgb").glob("*.jpg"))
    source = cv2.VideoCapture(str(args.video))
    fps = source.get(cv2.CAP_PROP_FPS)
    signatures = []
    try:
        while True:
            ok, frame = source.read()
            if not ok:
                break
            signatures.append(image_signature(frame))
    finally:
        source.release()
    if len(signatures) != len(uv) or len(rgb) != 99 or not np.isclose(fps, 30):
        raise ValueError("Expected frozen 592-frame clip and 99 AGILE tracking images")
    signatures = np.asarray(signatures)
    tips = [4, 8, 12, 16, 20]
    rows = []
    for i, image_path in enumerate(rgb):
        # Frozen tracking export samples every six frames. Verify the pixels
        # against nearby original frames and reject a mismatched export.
        frame = i * 6
        image = cv2.imread(str(image_path))
        score = np.abs(signatures[max(0, frame - 2):frame + 3] - image_signature(image)).mean((1, 2, 3))
        source_mae = float(score[min(frame, 2)])
        if source_mae > 10 or source_mae > float(score.min()) + 2:
            raise ValueError(f"Image-to-source check failed at tracked frame {i}: {score}")
        mask_file = args.agile / "seq/mask/object" / (image_path.stem + ".png")
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Missing object mask {mask_file}")
        mask = (mask > 0).astype(np.uint8)
        h, w = mask.shape
        py, px = np.nonzero(mask)
        width = np.ptp(px) + 1 if len(px) else 0
        tip_uv = uv[frame, tips] * [w / canvas_w, h / canvas_h]
        inside = (np.isfinite(tip_uv).all(axis=1) & (tip_uv[:, 0] >= 0) &
                  (tip_uv[:, 0] < w) & (tip_uv[:, 1] >= 0) & (tip_uv[:, 1] < h))
        known = inside & uv_valid[frame, tips] & valid[frame]
        dist = np.full(5, np.nan)
        if width and known.any():
            ds = signed_mask_distance(mask)
            xy = np.floor(tip_uv[known]).astype(int)
            dist[known] = ds[xy[:, 1], xy[:, 0]]
        opp = np.nanmin(dist[1:]) if np.isfinite(dist[1:]).any() else np.nan
        thumb = dist[0]
        near = bool(np.isfinite([thumb, opp]).all() and max(thumb, opp) <= .12 * width)
        surface_dist = np.full(5, np.nan)
        same_depth_frame = frame in anchors and np.allclose(
            depth_intrinsics[anchors[frame]], hand_intrinsics[frame], rtol=1e-5)
        if same_depth_frame and known.any() and width:
            anchor = anchors[frame]
            model_mask = cv2.resize(mask, (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST)
            model_mask = cv2.erode(model_mask, np.ones((3, 3), np.uint8))
            depth = depths[anchor]
            ys, xs = np.nonzero(model_mask & np.isfinite(depth) & (depth > 0))
            if len(xs) >= 10:
                z = depth[ys, xs]
                ray = np.c_[xs, ys, np.ones(len(xs))] @ np.linalg.inv(depth_intrinsics[anchor]).T
                surface = ray * z[:, None]
                surface_dist[known] = cKDTree(surface).query(xyz[frame, tips][known])[0] * 1000
        opposite_3d = np.nanmin(surface_dist[1:]) if np.isfinite(surface_dist[1:]).any() else np.nan
        row = dict(source_frame=frame, source_time_s=frame / fps, tracked_frame=i,
                   source_image_mae=source_mae, valid_right_tips=int(known.sum()),
                   object_mask_pixels=len(px), object_width_px=int(width),
                   thumb_signed_mask_px=float(thumb), opposing_signed_mask_px=float(opp),
                   thumb_index_3d_span_mm=float(np.linalg.norm(xyz[frame, 4] - xyz[frame, 8])*1000)
                   if valid[frame] else np.nan,
                   exact_depth_anchor=bool(same_depth_frame),
                   thumb_to_visible_bottle_3d_mm=float(surface_dist[0]),
                   opposite_to_visible_bottle_3d_mm=float(opposite_3d),
                   projected_bilateral_near=near)
        rows.append(row)
    ids = np.array([row["source_frame"] for row in rows])
    flags = np.array([row["projected_bilateral_near"] for row in rows])
    with (args.out / "source_contact_candidates.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with np.load(args.agile / "cam_similarity_to_ef3r.npz") as fit:
        residual = float(fit["resid_mean_mm"])
    report = dict(
        source_frames=len(signatures), source_fps=fps, ef3r_side="right", tracked_stride_source_frames=6,
        tracked_frames=len(rows), max_verified_source_image_mae=max(row["source_image_mae"] for row in rows),
        projected_candidate_intervals_sampled=intervals(flags, ids),
        exact_depth_anchor_frames=[row["source_frame"] for row in rows if row["exact_depth_anchor"]],
        depth_distance_frames=[row["source_frame"] for row in rows
                               if np.isfinite(row["thumb_to_visible_bottle_3d_mm"])],
        prior_cross_tracker_hand_registration_mean_mm=residual,
        metric_collision_frames_verified=False,
        method="EgoFound3R right thumb and opposing fingertips projected onto same-source bottle masks. "
               "Signed 2D distance and hand span are candidate evidence. "
               "When the frame and camera intrinsics match exactly, EgoFound3R depth "
               "lifts the bottle mask to visible 3D surface points. "
               "The point distances do not include the occluded side or establish mesh penetration.",
        missing_evidence="Dense reliable object geometry through the hand-object transitions.")
    (args.out / "source_contact_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
