"""Measure visible cyan rack geometry from exact source pixels and matched camera rays."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from file015_support_footprint import visible_rack


def consensus_plane(points, ransac_threshold):
    if len(points) < 10:
        return None, np.zeros(len(points), bool)
    rng = np.random.default_rng(0)
    best = np.zeros(len(points), bool)
    for _ in range(500):
        a, b, c = points[rng.choice(len(points), size=3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-8 or abs(normal[2]) < .94 * norm:
            continue
        inlier = np.abs((points - a) @ (normal / norm)) <= ransac_threshold
        if inlier.sum() > best.sum():
            best = inlier
    if best.sum() < 10:
        return None, best
    center = points[best].mean(0)
    _, _, axis = np.linalg.svd(points[best] - center, full_matrices=False)
    normal = axis[-1] * np.sign(axis[-1, 2])
    if normal[2] < .94:
        return None, best
    return (center, normal), best


def annotated_rim(observations, frames, tip):
    landmarks = {}
    for label, pixels in observations.items():
        rows, exact = [], []
        for source_frame, crop_pixel in pixels.items():
            if int(source_frame) not in frames:
                raise ValueError(f"Missing exact calibrated source F{source_frame}")
            P, lo, hi = frames[int(source_frame)]
            px = lo + np.asarray(crop_pixel) / [640, 440] * (hi-lo)
            rows.extend([(px[0]*P[2]-P[0]), (px[1]*P[2]-P[1])])
            exact.append((P, px))
        if len(exact) < 2:
            continue
        _, _, basis = np.linalg.svd(np.stack(rows))
        if abs(basis[-1, -1]) < 1e-9:
            continue
        world = basis[-1] / basis[-1, -1]
        projections = np.array([P @ world for P, _ in exact])
        errors = np.linalg.norm(projections[:, :2]/projections[:, 2, None] - [px for _, px in exact], axis=1)
        landmarks[label] = dict(point_m=world[:3].tolist(), source_frames=[int(frame) for frame in pixels],
                                source_rgb_xy=[px.tolist() for _, px in exact],
                                reprojection_errors_px=errors.tolist(),
                                horizontal_distance_to_tip_mm=float(np.linalg.norm((world[:3]-tip)[:2])*1000),
                                vertical_gap_from_visible_tip_mm=float((tip[2]-world[2])*1000),
                                accepted=bool((projections[:, 2] > 0).all() and errors.max() <= 4.0))
    accepted = np.array([value["point_m"] for value in landmarks.values() if value["accepted"]])
    result = dict(landmarks=landmarks, rim_plane=None, scope="visible corner correspondence only; no slot geometry")
    if len(accepted) < 3:
        return result
    center = accepted.mean(0)
    _, _, axes = np.linalg.svd(accepted - center, full_matrices=False)
    normal = axes[-1] * np.sign(axes[-1, 2])
    gap = float((tip-center) @ normal)
    hit = tip - gap * normal
    inside = False
    try:
        hull = ConvexHull(accepted[:, :2])
        inside = bool(np.all(hull.equations[:, :2] @ hit[:2] + hull.equations[:, 2] <= 0))
    except QhullError:
        pass
    if normal[2] >= .94:
        result["rim_plane"] = dict(center_m=center.tolist(), normal_up=normal.tolist(),
                                   signed_tip_gap_mm=1000*gap, projection_in_visible_corner_hull=inside)
    return result


def depth_at_landmarks(a, scene, views, known, scale, evidence):
    moge = a.episode / "paired-followup/moge_exact"
    meta = json.loads((moge / "export_metadata.json").read_text())
    mapping = {int(Path(entry["source"]).stem[1:]): entry["output"] for entry in meta["frames"]}
    by_frame = {v["frame"]: v for v in views}
    with np.load(scene, allow_pickle=False) as z:
        ras = z["depth"]
    for mark in evidence["landmarks"].values():
        stats = []
        for frame, px in zip(mark["source_frames"], mark["source_rgb_xy"]):
            if frame not in mapping:
                continue
            view = by_frame[frame]
            rgb_shape = view["image"].shape[:2]
            index = int(np.flatnonzero(known == frame)[0])
            ras_depth = ras[index] * scale
            moge_depth = cv2.imread(str(moge / "depth" / mapping[frame]), cv2.IMREAD_UNCHANGED).astype(float) / 1000.
            row = dict(source_frame=frame, triangulated_camera_depth_mm=float(
                (view["projector"] @ np.r_[mark["point_m"], 1.])[2] * 1000))
            for label, dep in (("ras", ras_depth), ("moge", moge_depth)):
                xy = np.rint(np.asarray(px) * np.array(dep.shape[::-1]) / rgb_shape[::-1]).astype(int)
                x, y = xy
                values = dep[max(y-2,0):y+3, max(x-2,0):x+3].ravel()
                values = values[np.isfinite(values) & (values > .01) & (values < 65.)]
                row[label + "_depth_p10_p50_p90_mm"] = (np.quantile(values, [.1,.5,.9])*1000).tolist() if len(values) else []
            stats.append(row)
        mark["exact_pixel_depth_check"] = stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("prior_fit", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rim-corners", type=Path)
    a = p.parse_args()
    prior = json.loads(a.prior_fit.read_text())
    track = a.episode / "paired-followup/identity_sam3_full_windows"
    source = json.loads((track / "frames.json").read_text())["source"]
    obj = json.loads((a.episode / "paired-followup/bottle_sam3d/reconstruction.json").read_text())
    with (track / "tracks.csv").open() as handle:
        masks = {int(row["source_frame"]): track / row["mask"] for row in csv.DictReader(handle)
                 if int(row["track_id"]) == obj["track_id"]}
    scene = a.episode / "paired-followup/dense_map/ras_dense_merged.npz"
    with np.load(scene, allow_pickle=False) as z:
        known = z["source_frames"]
        poses, K = z["w2c"], z["K_mean"]
        nh, nw = z["confidence"].shape[1:]
    calibration = json.loads((a.episode / "full_video/ras/coordinate_alignment.json").read_text())
    gravity, origin = np.asarray(calibration["R"]), np.asarray(calibration["t"])
    scale = json.loads((a.episode / "stage0-replay/stage0_provenance.json").read_text())["raw_RAS_scale_m_per_unit"]
    capture = cv2.VideoCapture(source)
    sift = cv2.SIFT_create(nfeatures=1200, contrastThreshold=.014)
    views = []
    for frame in prior["source_frames"]:
        if np.count_nonzero(known == frame) != 1 or frame not in masks:
            raise ValueError(f"Frame {frame} lacks one exact source observation")
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        if not ok or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
            raise ValueError(f"Failed exact video read for frame {frame}")
        h, w = image.shape[:2]
        mask = cv2.imread(str(masks[frame]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        rack = visible_rack(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask)
        if rack is None:
            continue
        ext = poses[int(np.flatnonzero(known == frame)[0])]
        orientation = gravity @ ext[:3, :3].T
        center = (gravity @ (-ext[:3, :3].T @ ext[:3, 3]) + origin) * scale
        intrinsic = np.diag([w/nw, h/nh, 1.]) @ K
        projector = intrinsic @ np.column_stack([orientation.T, -(orientation.T @ center)])
        border = cv2.dilate(rack.astype(np.uint8), np.ones((11, 11), np.uint8))
        border[mask > 0] = 0
        keys, features = sift.detectAndCompute(image, border)
        views.append(dict(frame=frame, image=image, rack=rack, bottle=mask, keys=keys, features=features,
                          projector=projector, center=center))
    capture.release()
    if len(views) < 2:
        raise ValueError("Need two exact cyan-rack source observations")
    match = cv2.BFMatcher(cv2.NORM_L2)
    all_points, pairs = [], []
    for left, right in itertools.combinations(views, 2):
        if left["features"] is None or right["features"] is None:
            continue
        forwards = match.knnMatch(left["features"], right["features"], k=2)
        backwards = match.knnMatch(right["features"], left["features"], k=2)
        reverse = {(c[0].trainIdx, c[0].queryIdx) for c in backwards if len(c) == 2 and c[0].distance < .78 * c[1].distance}
        common = [c[0] for c in forwards if len(c) == 2 and c[0].distance < .78 * c[1].distance
                  and (c[0].queryIdx, c[0].trainIdx) in reverse]
        row = dict(source_frames=[left["frame"], right["frame"]], mutual_matches=len(common), geometric_inliers=0)
        pairs.append(row)
        if not common:
            continue
        lxy, rxy = (np.asarray(a, dtype=float) for a in (
            [left["keys"][x.queryIdx].pt for x in common], [right["keys"][x.trainIdx].pt for x in common]))
        matrix = cv2.triangulatePoints(left["projector"], right["projector"], lxy.T, rxy.T).T
        valid = np.abs(matrix[:, 3]) > 1e-9
        points = matrix[valid, :3] / matrix[valid, 3, None]
        errors = []
        for view, observed in ((left, lxy), (right, rxy)):
            cam = np.column_stack([points, np.ones(len(points))]) @ view["projector"].T
            uv = cam[:, :2] / np.maximum(cam[:, 2, None], .0001)
            errors.append(np.where(cam[:, 2] > .01, np.linalg.norm(uv - observed[valid], axis=1), np.inf))
        rays = [points - view["center"] for view in (left, right)]
        rays = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in rays]
        parallax = np.rad2deg(np.arccos(np.clip((rays[0]*rays[1]).sum(1), -1., 1.)))
        accepted = (np.maximum(*errors) <= 3.5) & (parallax >= 2.)
        all_points.extend(points[accepted])
        row["geometric_inliers"] = int(accepted.sum())
        if accepted.any():
            row["median_reprojection_px"] = float(np.median(np.maximum(*errors)[accepted]))
            row["median_parallax_deg"] = float(np.median(parallax[accepted]))
    all_points = np.asarray(all_points).reshape(-1, 3)
    tip = np.asarray(prior["lower_visible_end"]["point_m"])
    local = all_points[np.linalg.norm(all_points[:, :2] - tip[:2], axis=1) <= .22]
    plane, inliers = consensus_plane(local, .012)
    report = dict(source=source, source_frames=[v["frame"] for v in views], pairs=pairs,
                  tip_m=tip.tolist(), local_points=len(local), plane_inliers=int(inliers.sum()),
                  support_status="unverified", plane=None)
    if plane is not None:
        center, normal = plane
        gap = (tip - center) @ normal
        projected = tip - gap * normal
        footprint = local[inliers, :2]
        covered = False
        try:
            hull = ConvexHull(footprint)
            covered = bool(np.all(hull.equations[:, :2] @ projected[:2] + hull.equations[:, 2] <= 0))
        except QhullError:
            pass
        report["plane"] = dict(point_m=center.tolist(), normal_up=normal.tolist(),
                               median_residual_mm=float(np.median(np.abs((local[inliers] - center) @ normal))*1000),
                               projected_tip_m=projected.tolist(), signed_tip_gap_mm=float(gap*1000),
                               footprint_contains_tip=covered)
    panels = []
    crop_frames = {}
    report["source_crops"] = []
    for view in views:
        image = view["image"].copy()
        for layer, color in ((view["rack"].astype(np.uint8), (245, 230, 55)), (view["bottle"], (220, 50, 220))):
            contours, _ = cv2.findContours(layer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, color, 3)
        if plane is not None:
            pop = np.column_stack([local[inliers], np.ones(int(inliers.sum()))]) @ view["projector"].T
            for x, y in np.rint(pop[:, :2]/pop[:, 2,None]).astype(int):
                cv2.circle(image, (x, y), 3, (40, 220, 90), -1)
        y, x = np.where(view["rack"])
        lo = np.maximum([x.min()-175, y.min()-120], 0)
        hi = np.minimum([x.max()+85, y.max()+70], image.shape[1::-1])
        crop_frames[view["frame"]] = (view["projector"], lo, hi)
        box = image[lo[1]:hi[1], lo[0]:hi[0]]
        contours, _ = cv2.findContours(view["rack"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boundary = max(contours, key=cv2.contourArea)
        vertices = cv2.approxPolyDP(boundary, .012 * cv2.arcLength(boundary, True), True).reshape(-1, 2)
        crop_vertices = np.rint((vertices-lo)*[640,440]/(hi-lo)).astype(int)
        ray = view["projector"] @ np.r_[tip, 1.]
        crop_tip = ((ray[:2]/ray[2]-lo)*[640,440]/(hi-lo)).tolist()
        report["source_crops"].append(dict(source_frame=view["frame"], crop_xy_min=lo.tolist(), crop_xy_max=hi.tolist(),
                                            cyan_contour_vertices_in_crop=crop_vertices.tolist(),
                                            triangulated_tip_in_crop=crop_tip))
        tile = cv2.resize(box, (640, 440))
        cv2.putText(tile, f'F{view["frame"]}   cyan: rack cue  |  magenta: bottle', (10,26),
                    cv2.FONT_HERSHEY_SIMPLEX, .63, (245, 245, 245), 2, cv2.LINE_AA)
        panels.append(tile)
    if a.rim_corners:
        evidence = annotated_rim(json.loads(a.rim_corners.read_text()), crop_frames, tip)
        depth_at_landmarks(a, scene, views, known, scale, evidence)
        report["annotated_rim_evidence"] = evidence
    a.out.mkdir(parents=True, exist_ok=False)
    cv2.imwrite(str(a.out / "visible_rack_views.jpg"), np.hstack(panels))
    (a.out / "rack_multiview.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
