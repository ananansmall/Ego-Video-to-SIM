
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parent
ep = root.parent
ras_dir = ep / "registration-keyframes.ruwkkg2l"
ras = np.load(ras_dir / "ras_raw.npz")
full = ras_dir / "full_ras_audit"
fits = json.loads((full / "visible_flask_pose_track_fits_fast.json").read_text())["fits"]
prior = np.array(fits["460"]["T_metric_from_scaled_local"])
reg = json.loads((ras_dir / "camera_mount_local_floor_1.json").read_text())
R = np.asarray(reg["rotation"])
t = np.asarray(reg["translation"])
scale = reg["scale"]
mesh = trimesh.load(ep / "replay-oven-agile.stageb-high/release_anchor/seq/object_pose/scaled_mesh.obj",
                    force="mesh", process=False)
vertices = mesh.convex_hull.vertices
K = ras["K_mean"]
reports = []
panels = []
# Keep the flask body between the lip and the first clearly occluded row.
# Above/below this strip, the rack and glove are not silhouette negatives.
valid_rows = {447: (38, 86), 450: (40, 97), 455: (34, 118)}
for frame, (low, high) in valid_rows.items():
    i = int(np.flatnonzero(ras["source_frames"] == frame)[0])
    candidate = np.load(root / f"source_masks/F{frame}_sam3_candidates.npz")["masks"][0].astype(np.uint8)
    n, components, stats, _ = cv2.connectedComponentsWithStats(candidate)
    assert n > 1
    mask = components == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    strip = np.zeros_like(mask)
    strip[low:high] = True
    observed = mask & strip
    w2c = ras["w2c"][i]
    camera_rot = R @ w2c[:3, :3].T
    camera_pos = scale * R @ (-w2c[:3, :3].T @ w2c[:3, 3]) + t

    def evaluate(p):
        rotation = Rotation.from_rotvec(p[3:]).as_matrix() @ prior[:3, :3]
        center = prior[:3, 3] + p[:3]
        world = vertices @ rotation.T + center
        camera = (world - camera_pos) @ camera_rot
        if camera[:, 2].min() <= .04:
            return 0., None, world, rotation
        q = camera @ K.T
        hull = cv2.convexHull(np.float32(q[:, :2] / q[:, 2, None]))
        hull = np.int32(np.rint(hull))
        pix = np.zeros(mask.shape, np.uint8)
        cv2.fillConvexPoly(pix, hull, 1)
        visible = (pix > 0) & strip
        iou = np.count_nonzero(visible & observed) / max(1, np.count_nonzero(visible | observed))
        return float(iou), hull, world, rotation

    def score(p):
        return 1. - evaluate(p)[0] + .12 * np.linalg.norm(p[:3]) + .015 * np.linalg.norm(p[3:])

    uv = np.column_stack(np.nonzero(observed))[:, ::-1].mean(0)
    center = camera_rot.T @ (prior[:3, 3] - camera_pos)
    ray = np.linalg.solve(K, [*uv, 1.])
    seed = np.r_[np.clip(camera_rot @ (ray * center[2] - center), -.15, .15), np.zeros(3)]
    guesses = [np.zeros(6), seed]
    for dz in (-.045, .045):
        other = seed.copy()
        other[2] = np.clip(other[2] + dz, -.15, .15)
        guesses.append(other)
    candidates = []
    for guess in guesses:
        result = minimize(score, guess, method="Powell", bounds=[(-.18,.18)] * 3 + [(-.9,.9)] * 3,
                          options={"maxiter": 65, "xtol": 1e-6, "ftol": 1e-6})
        candidates.append(result)
    ranked = sorted(candidates, key=lambda result: result.fun)
    poses = []
    for result in ranked:
        iou, hull, points, rotation = evaluate(result.x)
        T = np.eye(4)
        T[:3, :3] = rotation
        T[:3, 3] = prior[:3, 3] + result.x[:3]
        poses.append({"visible_strip_iou": iou, "fit_objective": float(result.fun),
                      "center_xyz_m": T[:3, 3].tolist(), "bottom_z_m": float(points[:, 2].min()),
                      "top_z_m": float(points[:, 2].max()), "T_world_from_scaled_mesh": T.tolist()})
    iou, hull, _, _ = evaluate(ranked[0].x)
    im = ras["rgb"][i, :, :, ::-1].copy()
    im[observed] = (.45 * im[observed] + .55 * np.array([240, 120, 35])).astype(np.uint8)
    cv2.polylines(im, [hull], True, (40, 225, 255), 2)
    cv2.putText(im, f"F{frame} visible-strip IoU {iou:.3f}", (10, 26), 0, .64, (255,255,255), 2)
    panels.append(im)
    depth = ras["depth"][i][observed] * scale
    depth = depth[np.isfinite(depth) & (depth > 0)]
    reports.append({"frame": frame, "sparse_ras_row": i, "sam3_candidate": 0,
                    "scored_rows_half_open": [low, high],
                    "visible_depth_percentiles_10_50_90_m": np.quantile(depth,[.1,.5,.9]).tolist(),
                    "candidates": poses})
assert cv2.imwrite(str(root / "visible_flask_447_455.jpg"), np.vstack(panels))
report = {"scope": "Same-frame sparse RAS calibration, fixed metric flask mesh, visible part only. Glass depth is reported for diagnosis. The unobserved neck and bottom do not constrain a pre-lift support pose.",
          "poses": reports}
(root / "visible_flask_447_455.json").write_text(json.dumps(report, indent=2) + "\n")
print([(row["frame"], [(round(p["visible_strip_iou"],3), round(p["bottom_z_m"],3)) for p in row["candidates"]]) for row in reports])
