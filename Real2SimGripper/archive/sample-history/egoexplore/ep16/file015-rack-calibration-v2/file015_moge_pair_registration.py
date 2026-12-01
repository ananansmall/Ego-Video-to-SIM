#!/usr/bin/env python3
"""Audit source-camera links using exact-frame MoGe depth and static image matches."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
EP = ROOT / "examples/egoexplore/ep16"
MOGE = EP / "paired-followup/moge_exact"
MASKS = EP / "paired-followup/identity_sam3_depthlinked"
OUT = EP / "file015-rack-calibration-v2"
FRAMES = [
    2108, 2130, 2145, 2160, 2174, 2187, 2202, 2217,
    4254, 4269, 4284, 4296, 4311, 4326, 4338, 4341,
    4353, 4368, 4380, 4395, 4410, 4424,
]


def read_views():
    metadata = json.loads((MOGE / "export_metadata.json").read_text())
    image_by_frame = {
        int(Path(row["source"]).stem[1:]): row["output"]
        for row in metadata["frames"]
    }
    views = {}
    for frame in FRAMES:
        if frame not in image_by_frame:
            continue
        name = Path(image_by_frame[frame]).stem
        image = cv2.imread(str(MOGE / "rgb" / f"{name}.png"), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(MOGE / "depth" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        valid = cv2.imread(str(MOGE / "valid_mask" / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
        K = np.loadtxt(MOGE / "intrinsics" / f"{name}.txt").astype(float)
        if image is None or depth is None or valid is None:
            raise FileNotFoundError(f"MoGe frame {frame} is incomplete")
        valid &= (depth > 0) & (depth < 65000)
        dynamic = np.zeros(valid.shape, dtype=bool)
        mask_path = MASKS / f"F{frame:06d}_id0000.png"
        if mask_path.is_file():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            dynamic = cv2.resize(mask, (image.shape[1], image.shape[0]),
                                 interpolation=cv2.INTER_NEAREST) > 0
        detect = np.full(valid.shape, 255, dtype=np.uint8)
        detect[dynamic | ~valid] = 0
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = cv2.SIFT_create(nfeatures=2400, contrastThreshold=0.012).detectAndCompute(
            gray, detect)
        views[frame] = {
            "name": name, "image": image, "depth_mm": depth.astype(np.float32),
            "valid": valid, "K": K, "dynamic": dynamic,
            "keypoints": keypoints, "descriptors": descriptors,
        }
    return views


def mutual_matches(a, b):
    if a["descriptors"] is None or b["descriptors"] is None:
        return np.empty((0, 2), dtype=int)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio(query, train):
        rows = matcher.knnMatch(query, train, k=2)
        return {m.queryIdx: m.trainIdx for pair in rows if len(pair) == 2
                for m, n in [pair] if m.distance < 0.75 * n.distance}

    ab = ratio(a["descriptors"], b["descriptors"])
    ba = ratio(b["descriptors"], a["descriptors"])
    return np.asarray([(i, j) for i, j in ab.items() if ba.get(j) == i], dtype=int).reshape(-1, 2)


def backproject(view, uv):
    xy = np.rint(uv).astype(int)
    xy[:, 0] = np.clip(xy[:, 0], 0, view["depth_mm"].shape[1] - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, view["depth_mm"].shape[0] - 1)
    z = view["depth_mm"][xy[:, 1], xy[:, 0]] / 1000.0
    rays = np.linalg.solve(view["K"], np.column_stack((uv, np.ones(len(uv)))).T).T
    xyz = rays * z[:, None]
    ok = view["valid"][xy[:, 1], xy[:, 0]] & np.isfinite(xyz).all(1)
    ok &= (z > 0.05) & (z < 5.0)
    return xyz, ok


def solve(src, dst, uv_src, uv_dst, seed):
    xyz, ok = backproject(src, uv_src)
    xyz, uv_dst = xyz[ok], uv_dst[ok]
    if len(xyz) < 12:
        return {"usable_points": int(len(xyz)), "status": "too_few_depth_valid_matches"}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(xyz))
    split = max(8, int(round(0.7 * len(xyz))))
    train, test = order[:split], order[split:]
    if len(test) < 3:
        test = train[-max(3, len(train) // 4):]
        train = train[:-len(test)]
    ok_pnp, rvec, tvec, inliers = cv2.solvePnPRansac(
        xyz[train].astype(np.float32), uv_dst[train].astype(np.float32),
        dst["K"], None, iterationsCount=1000, reprojectionError=3.0,
        confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok_pnp or inliers is None or len(inliers) < 8:
        return {"usable_points": int(len(xyz)), "train_points": int(len(train)),
                "test_points": int(len(test)), "status": "pnp_failed"}
    inlier_ids = train[inliers.ravel()]
    rvec, tvec = cv2.solvePnPRefineLM(xyz[inlier_ids], uv_dst[inlier_ids],
                                     dst["K"], None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, tvec.ravel()
    projected = cv2.projectPoints(xyz[test], rvec, tvec, dst["K"], None)[0][:, 0]
    err = np.linalg.norm(projected - uv_dst[test], axis=1)
    train_projected = cv2.projectPoints(xyz[inlier_ids], rvec, tvec, dst["K"], None)[0][:, 0]
    train_err = np.linalg.norm(train_projected - uv_dst[inlier_ids], axis=1)
    return {
        "status": "ok", "usable_points": int(len(xyz)),
        "train_points": int(len(train)), "test_points": int(len(test)),
        "ransac_inliers": int(len(inlier_ids)),
        "train_reprojection_p50_p95_px": [float(np.median(train_err)), float(np.quantile(train_err, 0.95))],
        "heldout_reprojection_p50_p95_px": [float(np.median(err)), float(np.quantile(err, 0.95))],
        "T_dst_from_src": T.tolist(),
    }


def run_pair(views, fa, fb):
    a, b = views[fa], views[fb]
    matches = mutual_matches(a, b)
    ua = np.asarray([a["keypoints"][i].pt for i in matches[:, 0]], dtype=float).reshape(-1, 2)
    ub = np.asarray([b["keypoints"][i].pt for i in matches[:, 1]], dtype=float).reshape(-1, 2)
    forward = solve(a, b, ua, ub, seed=fa + fb)
    reverse = solve(b, a, ub, ua, seed=fb + fa + 1)
    closure = None
    if forward["status"] == reverse["status"] == "ok":
        Tbf = np.asarray(forward["T_dst_from_src"])
        Taf = np.asarray(reverse["T_dst_from_src"])
        E = Taf @ Tbf
        closure = {
            "translation_mm": float(np.linalg.norm(E[:3, 3]) * 1000),
            "rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1)))),
        }
    return {
        "source_frames": [fa, fb], "mutual_matches": int(len(matches)),
        "forward": forward, "reverse": reverse, "forward_reverse_closure": closure,
    }


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(716)
    views = read_views()
    pairs = []
    for a, b in zip(FRAMES, FRAMES[1:]):
        if a in views and b in views and (a < 3000) == (b < 3000):
            pairs.append(run_pair(views, a, b))
    for a, b in ((4284, 4341), (4296, 4341), (2108, 2202), (2145, 2202)):
        if a in views and b in views:
            pairs.append(run_pair(views, a, b))
    report = {
        "method": "mutual SIFT correspondences + held-out PnP with exact per-frame MoGe z-depth",
        "source_video": "/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-015.mp4",
        "depth_units": "millimetres converted to metres; no global camera pose or support height used",
        "frames": sorted(views), "pairs": pairs,
    }
    (OUT / "moge_pair_registration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"frames": report["frames"], "pairs": [
        {"frames": p["source_frames"], "matches": p["mutual_matches"],
         "fwd": {k: v for k, v in p["forward"].items() if k != "T_dst_from_src"},
         "rev": {k: v for k, v in p["reverse"].items() if k != "T_dst_from_src"},
         "closure": p["forward_reverse_closure"]} for p in pairs]}, indent=2))


if __name__ == "__main__":
    main()
