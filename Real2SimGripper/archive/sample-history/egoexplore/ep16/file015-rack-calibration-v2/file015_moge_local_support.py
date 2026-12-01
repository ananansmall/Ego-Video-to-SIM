#!/usr/bin/env python3
"""Same-frame test of the vial lower mask against nearby MoGe tabletop depth."""
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
EP = ROOT / "examples/egoexplore/ep16"
MOGE = EP / "paired-followup/moge_exact"
MASKS = EP / "paired-followup/identity_sam3_depthlinked"
OUT = EP / "file015-rack-calibration-v2"
FRAMES = [4284, 4296]


def fit_plane(points, seed):
    rng = np.random.default_rng(seed)
    n = len(points)
    if n < 30:
        raise ValueError(f"only {n} candidate tabletop pixels")
    ids = rng.choice(n, min(n, 8000), replace=False)
    sample = points[ids]
    best = np.zeros(n, dtype=bool)
    threshold = 0.006
    for _ in range(1200):
        a, b, c = sample[rng.integers(len(sample), size=3)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal /= norm
        inlier = np.abs((points - a) @ normal) < threshold
        if inlier.sum() > best.sum():
            best = inlier
    if best.sum() < 30:
        raise ValueError(f"plane fit found only {best.sum()} inliers from {n}")
    center = points[best].mean(axis=0)
    _, _, vh = np.linalg.svd(points[best] - center, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal
    residual = (points - center) @ normal
    return center, normal, best, residual


def backproject(depth_mm, K):
    h, w = depth_mm.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    z = depth_mm.astype(np.float32) / 1000.0
    return np.stack(((xx - K[0, 2]) * z / K[0, 0],
                     (yy - K[1, 2]) * z / K[1, 1], z), axis=-1)


def load_frame(frame, output_name):
    rgb = cv2.imread(str(MOGE / "rgb" / output_name), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(MOGE / "depth" / output_name), cv2.IMREAD_UNCHANGED)
    valid = cv2.imread(str(MOGE / "valid_mask" / output_name), cv2.IMREAD_GRAYSCALE) > 0
    K = np.loadtxt(MOGE / "intrinsics" / Path(output_name).with_suffix(".txt").name)
    mask = cv2.imread(str(MASKS / f"F{frame:06d}_id0000.png"), cv2.IMREAD_GRAYSCALE)
    if rgb is None or depth is None or valid is None or mask is None:
        raise FileNotFoundError(f"incomplete MoGe/mask data for F{frame}")
    mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    valid &= (depth > 0) & (depth < 65000)
    return rgb, depth, valid, K, mask


def analyze(frame, output_name):
    rgb, depth, valid, K, mask = load_frame(frame, output_name)
    h, w = depth.shape
    ys, xs = np.where(mask & valid)
    if not len(xs):
        raise ValueError(f"no valid vial-mask depth in F{frame}")
    y_bottom = int(ys.max())
    bottom = mask & valid & (np.indices(mask.shape)[0] >= y_bottom - 6)
    bx, by = float(np.median(np.where(bottom)[1])), float(np.median(np.where(bottom)[0]))

    # Bright, low-chroma pixels immediately left of the vial are the local white worktop.
    # The SAM mask excludes the vial; chroma removes cyan rack plastic and dark rack.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    x0, x1 = max(0, int(bx) - 72), max(0, int(bx) - 5)
    y0, y1 = max(0, y_bottom - 35), min(h, y_bottom + 25)
    roi = np.zeros((h, w), dtype=bool)
    roi[y0:y1, x0:x1] = True
    table = roi & valid & ~mask & (saturation < 45) & (value > 125)
    cloud = backproject(depth, K)
    pts = cloud[table]
    center, normal, inliers, residual = fit_plane(pts, frame)

    bottom_pts = cloud[bottom]
    signed = (bottom_pts - center) @ normal
    ray = np.linalg.solve(K, np.asarray([bx, by, 1.0], dtype=float))
    plane_z_at_bottom_ray = float((normal @ center) / (normal @ ray))
    table_resid = residual[inliers]

    # Cyan pixels are reported separately as visible rack plastic, not as a floor.
    cyan = (hsv[:, :, 0] >= 75) & (hsv[:, :, 0] <= 105) & (saturation > 50) & (value > 50) & valid
    local_cyan = cyan & (np.indices(mask.shape)[0] >= y_bottom - 65) & (np.indices(mask.shape)[0] <= y_bottom + 10)
    cyan_points = cloud[local_cyan]
    rack_depth = (float(np.median(depth[local_cyan])) if local_cyan.any() else None)
    near = local_cyan & (np.indices(mask.shape)[1] >= bx - 50) & (np.indices(mask.shape)[1] <= bx + 50)
    near_cyan_points = cloud[near]
    near_cyan_signed = (near_cyan_points - center) @ normal if len(near_cyan_points) else np.asarray([])

    vis = rgb.copy()
    vis[table] = (255, 0, 255)
    vis[local_cyan] = (255, 255, 0)
    vis[bottom] = (0, 0, 255)
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 1)
    cv2.circle(vis, (int(round(bx)), int(round(by))), 5, (0, 255, 0), 1)
    cv2.putText(vis, f"F{frame}: bottom-plane {np.median(signed)*1000:.1f} mm", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / f"sameframe_F{frame}_overlay.jpg"), vis)
    depth_vis = cv2.applyColorMap(
        np.clip((depth.astype(np.float32) - 600.0) / 500.0 * 255.0, 0, 255).astype(np.uint8),
        cv2.COLORMAP_TURBO)
    depth_vis = cv2.addWeighted(rgb, 0.45, depth_vis, 0.55, 0)
    depth_vis[bottom] = (0, 0, 255)
    cv2.circle(depth_vis, (int(round(bx)), int(round(by))), 5, (0, 255, 0), 1)
    cv2.putText(depth_vis, "depth color: 600-1100mm", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / f"sameframe_F{frame}_depth.jpg"), depth_vis)

    def quantiles(values):
        return [float(x) for x in np.quantile(values, [0.05, 0.5, 0.95])]

    return {
        "frame": frame,
        "moge_output": output_name,
        "K": K.tolist(),
        "image_size": [w, h],
        "sam_vial_mask_bounds_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        "vial_bottom_band_pixels": int(bottom.sum()),
        "vial_bottom_band_median_pixel_xy": [bx, by],
        "table_roi_xyxy": [x0, y0, x1, y1],
        "table_candidate_pixels": int(len(pts)),
        "table_plane_inliers": int(inliers.sum()),
        "table_plane_point_camera_median": [float(x) for x in center],
        "table_plane_normal_camera": [float(x) for x in normal],
        "table_plane_fit_abs_residual_mm_p05_p50_p95": quantiles(np.abs(table_resid) * 1000),
        "table_plane_expected_z_at_bottom_pixel_mm": plane_z_at_bottom_ray * 1000,
        "vial_bottom_measured_z_at_median_pixel_mm": float(np.median(bottom_pts[:, 2]) * 1000),
        "vial_bottom_signed_distance_to_table_plane_mm_p05_p50_p95": quantiles(signed * 1000),
        "vial_bottom_z_mm_p05_p50_p95": quantiles(bottom_pts[:, 2] * 1000),
        "vial_bottom_xyz_camera_median": [float(x) for x in np.median(bottom_pts, axis=0)],
        "cyan_rack_proxy_pixels_local": int(local_cyan.sum()),
        "cyan_rack_proxy_depth_mm_median": rack_depth,
        "cyan_proxy_mean_3d": [float(x) for x in cyan_points.mean(axis=0)] if len(cyan_points) else None,
        "near_bottle_cyan_pixels": int(near.sum()),
        "near_bottle_cyan_signed_distance_to_table_mm_p05_p50_p95": quantiles(near_cyan_signed * 1000) if len(near_cyan_signed) else None,
        "limitations": [
            "MoGe is predicted monocular depth, not hardware depth.",
            "The cyan mask is a color proxy for visible rack surfaces and does not identify hidden slot floor or inner walls.",
            "Same-frame plane proximity cannot prove load-bearing contact.",
        ],
    }


def main():
    metadata = json.loads((MOGE / "export_metadata.json").read_text())
    by_frame = {int(Path(r["source"]).stem[1:]): r["output"] for r in metadata["frames"]}
    report = {
        "method": "same-frame exact MoGe depth; robust local plane fit to nearby bright low-chroma tabletop; compare SAM vial lower mask band",
        "source": "paired-followup/moge_exact plus identity_sam3_depthlinked vial masks",
        "frames": [analyze(f, by_frame[f]) for f in FRAMES],
    }
    path = OUT / "sameframe_support_depth.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)
    for r in report["frames"]:
        print(f"F{r['frame']}: bottom-plane mm p05/p50/p95="
              f"{r['vial_bottom_signed_distance_to_table_plane_mm_p05_p50_p95']}; "
              f"table abs residual mm={r['table_plane_fit_abs_residual_mm_p05_p50_p95']}; "
              f"N={r['table_candidate_pixels']} / {r['table_plane_inliers']}")


if __name__ == "__main__":
    main()
