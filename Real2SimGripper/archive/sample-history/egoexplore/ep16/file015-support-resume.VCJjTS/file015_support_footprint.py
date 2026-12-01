"""Audit source-view support patches around the fitted bottle footprint."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
import trimesh


def surface_patches(points, footprint, radius):
    if len(points) < 20:
        return []
    dz = .008
    bins = np.arange(points[:, 2].min() - dz, points[:, 2].max() + 2 * dz, dz)
    votes, _ = np.histogram(points[:, 2], bins=bins)
    density = np.convolve(votes, [1, 1, 1], mode="same")
    candidates = []
    for i in np.argsort(density)[::-1]:
        height = (bins[i] + bins[i + 1]) / 2
        if density[i] < 20:
            break
        if any(abs(height - patch["height_m"]) < 2.5 * dz for patch in candidates):
            continue
        rows = np.abs(points[:, 2] - height) < 1.5 * dz
        band = points[rows]
        height = float(np.median(band[:, 2]))
        offsets = band[:, :2] - footprint
        # Restrict coverage evidence to the near neighborhood of the bottle.
        near = offsets[np.linalg.norm(offsets, axis=1) <= radius * 2.5]
        inside = False
        if len(near) >= 3:
            try:
                inside = bool(np.all(ConvexHull(near).equations[:, 2] <= 0.))
            except QhullError:
                pass
        angles = np.arctan2(near[:, 1], near[:, 0])
        sectors = len(np.unique(np.floor((angles + np.pi) / (np.pi / 4))))
        candidates.append(dict(height_m=height, votes=int(len(band)), near_votes=int(len(near)),
                               patch_surrounds_footprint=inside, occupied_sectors=sectors,
                               p90_plane_residual_mm=float(np.quantile(abs(band[:, 2] - height), .90)*1000)))
        if len(candidates) == 6:
            break
    return candidates


def measure(world, confidence, mask, footprint, bottom, radius):
    expanded = cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0
    dx, dy = np.gradient(world, axis=(1, 0))
    normal = np.cross(dx, dy)
    norm = np.linalg.norm(normal, axis=2)
    squared = ((world[:, :, :2] - footprint)**2).sum(-1)
    neighborhood = ((squared > (radius*.65)**2) & (squared < (radius*4)**2)
                    & (abs(world[:, :, 2] - bottom) < radius * 8))
    good = (neighborhood & ~expanded & np.isfinite(world).all(2) & confidence
            & (norm > 1e-10) & (abs(normal[:, :, 2]) > norm * np.cos(np.deg2rad(20))))
    candidates = surface_patches(world[good], footprint, radius)
    for level in candidates:
        level["bottom_gap_mm"] = (bottom - level["height_m"]) * 1000
    return good, candidates


def visible_rack(rgb, mask):
    # Diagnostic color cue for this translucent rack. It does not predict a slot or infer collision.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    cyan = cv2.inRange(hsv, (75, 52, 55), (105, 255, 255))
    cyan[mask > 0] = 0
    cyan = cv2.morphologyEx(cyan, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cyan)
    distance = cv2.distanceTransform(np.uint8(mask == 0), cv2.DIST_L2, 5)
    ids = [index for index in range(1, count)
           if stats[index, cv2.CC_STAT_AREA] >= 200 and (distance[labels == index] < 16).any()]
    return labels == max(ids, key=lambda index: stats[index, cv2.CC_STAT_AREA]) if ids else None


def triangulate(views, name):
    constraints, rhs = [], []
    for v in views:
        ray = v["rotation"] @ np.linalg.solve(v["intrinsic"], [*v[name], 1.])
        ray /= np.linalg.norm(ray)
        perpendicular = np.eye(3) - np.outer(ray, ray)
        constraints.append(perpendicular)
        rhs.append(perpendicular @ v["center"])
    point = np.linalg.lstsq(np.concatenate(constraints), np.concatenate(rhs), rcond=None)[0]
    errors = []
    for v in views:
        projection = v["intrinsic"] @ (v["rotation"].T @ (point - v["center"]))
        if projection[2] <= 0:
            return None
        errors.append(float(np.linalg.norm(projection[:2] / projection[2] - v[name])))
    return dict(point_m=point.tolist(), reprojection_pixel_errors=errors)


def fit_shared_pose(mesh, views, cap, lower):
    axis = int(np.argmax(mesh.extents))
    target = cap - lower
    target /= np.linalg.norm(target)
    original = views[0]["pose"][:3, :3]
    ref = original[:, axis]
    target = target if ref @ target >= 0 else -target
    cross = np.cross(ref, target)
    sine = np.linalg.norm(cross)
    rotvec = np.arctan2(sine, ref @ target) * cross / max(sine, 1e-12)
    orientation = Rotation.from_rotvec(rotvec).as_matrix() @ original
    points = mesh.vertices @ orientation.T
    faces = mesh.faces
    center = .5 * (cap + lower)

    def silhouette(world, view):
        position = (world - view["center"]) @ view["rotation"]
        image = (position @ view["intrinsic"].T)[:, :2] / position[:, 2, None]
        uv = np.rint(image * .5).astype(np.int32)
        predicted = np.zeros_like(view["mask"], dtype=np.uint8)
        for tri in uv[faces]:
            cv2.fillConvexPoly(predicted, tri, 1)
        return predicted.astype(bool)

    def ious(params, selected):
        result = []
        for v in selected:
            m = v["mask"]
            predicted = silhouette(points * params[3] + center + params[:3], v)
            result.append(float((m & predicted).sum() / (m | predicted).sum()))
        return result

    length_ratio = float(np.linalg.norm(cap - lower) / mesh.extents[axis])
    baseline = np.array([0., 0., 0., np.clip(length_ratio, .65, 1.75)])
    bounds = [(-.075, .075)] * 3 + [(.65, 1.75)]

    def optimize(selected):
        return minimize(lambda x: 1. - np.mean(ious(x, selected)), baseline,
                        method="Powell", bounds=bounds, options=dict(maxfev=340, xtol=.0015, ftol=.0005)).x

    output = []
    for holdout in range(len(views)):
        training = [v for i, v in enumerate(views) if i != holdout]
        p = optimize(training)
        output.append(dict(heldout_source_frame=views[holdout]["frame"], scale=float(p[3]),
                           heldout_mask_iou=ious(p, [views[holdout]])[0],
                           train_mask_iou=ious(p, training),
                           predicted_mesh_bottom_m=float((points[:, 2] * p[3] + center[2] + p[2]).min())))
    p = optimize(views)
    fitted_world = points * p[3] + center + p[:3]
    summary = dict(scale=float(p[3]), mesh_bottom_m=float(fitted_world[:, 2].min()),
                   R_world_object=orientation.tolist(), t_world_object_m=(center + p[:3]).tolist(),
                   mask_iou=[], mask_iou_stage0=[])
    panels = []
    for v in views:
        original_world = mesh.vertices @ v["pose"][:3, :3].T + v["pose"][:3, 3]
        original_mask, fitted = silhouette(original_world, v), silhouette(fitted_world, v)
        m = v["mask"]
        rows = []
        for label, render in [("Frozen Stage 0", original_mask), ("Shared silhouette fit", fitted)]:
            iou = float((m & render).sum() / (m | render).sum())
            summary["mask_iou" if label == "Shared silhouette fit" else "mask_iou_stage0"].append(iou)
            im = cv2.resize(v["rgb"][:, :, ::-1], m.shape[::-1], interpolation=cv2.INTER_AREA)
            for layer, color in [(m, (40, 225, 75)), (render, (45, 160, 245))]:
                contours, _ = cv2.findContours(layer.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(im, contours, -1, color, 1)
            cv2.putText(im, f'F{v["frame"]} {label}  IoU={iou:.2f}', (5, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, .41, (250, 250, 250), 1, cv2.LINE_AA)
            rows.append(im)
        panels.append(np.hstack(rows))
    return dict(mask_objective_holdout=output, all_views_diagnostic=summary), np.vstack(panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("registration_metrics", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = args.episode
    stage = root / "stage0-replay"
    paired = root / "paired-followup"
    track = paired / "identity_sam3_full_windows"
    asset = json.loads((paired / "bottle_sam3d/reconstruction.json").read_text())
    attempts = {x["source_frame"]: x for x in json.loads(args.registration_metrics.read_text())["frames"]}
    with (track / "tracks.csv").open() as stream:
        masks = {int(r["source_frame"]): track / r["mask"] for r in csv.DictReader(stream)
                 if int(r["track_id"]) == asset["track_id"]}
    trace = np.load(stage / "stage0_trace.npz", allow_pickle=False)
    frames = trace["src_frames"]
    poses = trace["T_world_object"]
    raw = np.load(paired / "dense_map/ras_dense_merged.npz", allow_pickle=False)
    align = json.loads((root / "full_video/ras/coordinate_alignment.json").read_text())
    gravity_rotation, gravity_translation = np.asarray(align["R"]), np.asarray(align["t"])
    mpu = json.loads((stage / "stage0_provenance.json").read_text())["raw_RAS_scale_m_per_unit"]
    pointmaps, confidence = raw["points"], raw["confidence"]
    extrinsics = raw["w2c"]
    color_frames = raw["rgb"]
    moge = paired / "moge_exact"
    depth_files = {int(Path(row["source"]).stem[1:]): row["output"] for row in
                   json.loads((moge / "export_metadata.json").read_text())["frames"]}
    mesh = trimesh.load(stage / "bottle_metric.glb", force="mesh")
    radius = float(np.sort(mesh.extents)[1] / 2)
    reports = []
    images = []
    stationary_views = []
    for i, frame in enumerate(raw["source_frames"]):
        if frame not in masks or frame < frames[0] or frame > frames[-1]:
            continue
        j = int(np.argmin(abs(frames - frame)))
        T = poses[j]
        transformed = mesh.vertices @ T[:3, :3].T + T[:3, 3]
        z_reference = float(transformed[:, 2].min())
        footprint = np.median(transformed[transformed[:, 2] <= z_reference + .006, :2], axis=0)
        world = (pointmaps[i] @ gravity_rotation.T + gravity_translation) * mpu
        h, w = world.shape[:2]
        mask = cv2.resize(cv2.imread(str(masks[frame]), cv2.IMREAD_GRAYSCALE), (w, h),
                          interpolation=cv2.INTER_NEAREST)
        fitted = attempts.get(int(frame), {})
        prior_fit_ok = fitted.get("icp_median_resid_mm", float("inf")) < 25 and fitted.get("iou_after", 0) > .4
        bottom = fitted["bottom_z"] if prior_fit_ok else z_reference
        ras_confidence = confidence[i] >= np.nanmedian(confidence[i])
        good, candidates = measure(world, ras_confidence, mask, footprint, bottom, radius)
        rack = visible_rack(color_frames[i], mask)
        report = dict(source_frame=int(frame), reference_source_frame=int(frames[j]),
                      projected_bottle_footprint_m=footprint.tolist(),
                      footprint_source="frozen Stage 0 object pose",
                      bottom_m=bottom, bottom_from_prior_icp=prior_fit_ok,
                      ground_plane_candidates=candidates)
        if rack is not None:
            rack_good = rack & ras_confidence & np.isfinite(world).all(2)
            pts = world[rack_good]
            if len(pts):
                offsets = np.linalg.norm(pts[:, :2] - footprint, axis=1)
                close = pts[offsets < radius * 2.5]
                report["visible_rack_candidate"] = dict(
                    rgb_pixels=int(rack.sum()), depth_points=len(pts), near_footprint_points=len(close),
                    height_p10_p50_p90_m=np.quantile(pts[:, 2], [.1, .5, .9]).tolist(),
                    near_height_p10_p50_p90_m=np.quantile(close[:, 2], [.1, .5, .9]).tolist() if len(close) else [],
                    source_pixel_gap_from_bottle=float(cv2.distanceTransform(
                        np.uint8(mask == 0), cv2.DIST_L2, 5)[rack].min()))
        reports.append(report)
        if frame in depth_files:
            name = depth_files[frame]
            depth = cv2.imread(str(moge / "depth" / name), cv2.IMREAD_UNCHANGED)
            intrinsic = np.loadtxt(moge / "intrinsics" / (Path(name).stem + ".txt"))
            if depth.shape != mask.shape:
                raise ValueError(f"MoGe depth and SAM3 mask canvas differ in F{frame}")
            yy, xx = np.indices(mask.shape)
            pixels = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
            pc = (pixels @ np.linalg.inv(intrinsic).T) * (depth[:, :, None] / 1000.)
            ext = extrinsics[i]
            raw_center = -ext[:3, :3].T @ ext[:3, 3]
            center = (gravity_rotation @ raw_center + gravity_translation) * mpu
            mw = pc @ (gravity_rotation @ ext[:3, :3].T).T + center
            valid = (depth > 0) & (depth < 65535)
            inner = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0
            pairs = inner & valid & ras_confidence & np.isfinite(world).all(2)
            if pairs.sum() >= 25:
                offset = np.median(mw[pairs] - world[pairs], axis=0)
                _, mc = measure(mw, valid, mask, footprint + offset[:2], bottom + offset[2], radius)
                report["moge_crosscheck"] = dict(paired_bottle_pixels=int(pairs.sum()),
                                                  masked_surface_offset_mm=(offset * 1000).tolist(),
                                                  independent_local_candidates=mc)
        if prior_fit_ok:
            y, x = np.where(mask > 0)
            lo, hi = np.quantile(y, [.08, .92])
            ext = extrinsics[i]
            center = (gravity_rotation @ (-ext[:3, :3].T @ ext[:3, 3]) + gravity_translation) * mpu
            stationary_views.append(dict(frame=int(frame), center=center, intrinsic=raw["K_mean"],
                                         rotation=gravity_rotation @ ext[:3, :3].T,
                                         cap=[np.median(x[y <= lo]), np.median(y[y <= lo])],
                                         lower=[np.median(x[y >= hi]), np.median(y[y >= hi])],
                                         pose=T, rgb=color_frames[i], mask=cv2.resize(mask, (w//2, h//2),
                                                                 interpolation=cv2.INTER_NEAREST)>0))
            image = np.ascontiguousarray(color_frames[i][:, :, ::-1])
            for level, color in zip(candidates, [(20, 220, 80), (40, 130, 250), (200, 150, 30)]):
                sample = good & (abs(world[:, :, 2] - level["height_m"]) < .012)
                image[sample] = (.32 * image[sample] + .68 * np.array(color)).astype(np.uint8)
            contour, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contour, -1, (230, 50, 220), 2)
            if rack is not None:
                rack_outline, _ = cv2.findContours(rack.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, rack_outline, -1, (250, 240, 40), 2)
            cv2.putText(image, f"F{frame} | magenta: bottle | colors: candidate points", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .59, (230, 240, 240), 2, cv2.LINE_AA)
            images.append(image)
    args.out.mkdir(parents=True, exist_ok=False)
    if images:
        cv2.imwrite(str(args.out / "candidates.jpg"), np.vstack(images))
    (args.out / "footprint_support.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    if len(stationary_views) > 2:
        check = dict(
            scope="hypothesis test: same stationary bottle across accepted ICP views; silhouette landmarks may move with view",
            source_frames=[v["frame"] for v in stationary_views],
            cap=triangulate(stationary_views, "cap"), lower_visible_end=triangulate(stationary_views, "lower"))
        if check["cap"] and check["lower_visible_end"]:
            # The shared axis/camera diagnostic uses all views. The mask objective excludes each heldout view.
            check["shared_axis_mask_fit"], panel = fit_shared_pose(
                mesh, stationary_views, np.array(check["cap"]["point_m"]), np.array(check["lower_visible_end"]["point_m"]))
            cv2.imwrite(str(args.out / "shared_silhouette_ab.jpg"), panel)
        (args.out / "stationary_triangulation.json").write_text(json.dumps(check, indent=2) + "\n")
    print(f"Audited {len(reports)} exact dense-map / SAM3 frames")


if __name__ == "__main__":
    main()
