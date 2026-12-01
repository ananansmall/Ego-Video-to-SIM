"""Check local camera registration from opaque workbench features tracked through source RGB."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def image(cap, source):
    cap.set(cv2.CAP_PROP_POS_FRAMES, source)
    ok, result = cap.read()
    if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != source + 1:
        raise ValueError(f"Could not decode exact source frame {source}")
    return result


def pnp(points, pixels, K):
    # Evaluate associations held out of the PnP fit.
    eval_mask = np.random.default_rng(151).random(len(pixels)) < .25
    train, test = ~eval_mask, eval_mask
    if train.sum() < 20 or test.sum() < 6:
        return None
    ok, rot, pos, ids = cv2.solvePnPRansac(
        points[train], pixels[train], K, None, iterationsCount=600,
        reprojectionError=4., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or len(ids) < 12:
        return None
    used = np.flatnonzero(train)[ids.ravel()]
    rot, pos = cv2.solvePnPRefineLM(points[used], pixels[used], K, None, rot, pos)
    inferred = cv2.projectPoints(points[test], rot, pos, K, None)[0][:, 0]
    err = np.linalg.norm(inferred - pixels[test], axis=1)
    return rot, pos, len(used), int(test.sum()), np.quantile(err, [.5, .95])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("map", type=Path)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("old_evidence", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--meters-per-unit", type=float, required=True)
    parser.add_argument("--anchor", type=int, required=True)
    parser.add_argument("--holdout", type=int, default=4341)
    parser.add_argument("--observed-rim-xy", type=float, nargs=2, default=[431, 806])
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(args.video))
    img = image(cap, args.anchor)
    ratio = .75
    img = cv2.resize(img, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    with np.load(args.map, allow_pickle=False) as data:
        exact = data["source_frames"]
        ref = np.flatnonzero(exact == args.anchor).item()
        nh, nw = data["rgb"].shape[1:3]
        K = np.diag([w / nw, h / nh, 1.]) @ data["K_mean"]
        atlas = data["w2c"]
        scene_points = data["points"][ref]
        conf = data["confidence"][ref]
    alignment = json.loads(args.alignment.read_text())
    R, origin = np.asarray(alignment["R"]), np.asarray(alignment["t"])
    scale = args.meters_per_unit
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, (72, 60, 72), (105, 255, 255))
    mask = cv2.dilate(cyan, np.ones((19, 19), np.uint8)) == 0
    ypix, xpix = np.ogrid[:h, :w]
    mask &= (ypix > .10 * h) & (ypix < .78 * h) & (xpix > .20 * w) & (xpix < .94 * w)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pixel = cv2.goodFeaturesToTrack(gray, 900, .004, 7., mask.astype(np.uint8) * 255)[:, 0]
    dx, dy = np.int32(pixel * [nw / w, nh / h]).T
    points = (scene_points[dy, dx] @ R.T + origin) * scale
    valid = np.isfinite(points).all(1) & (conf[dy, dx] > np.quantile(conf, .35))
    points, tracks = points[valid], pixel[valid].reshape(-1, 1, 2)
    assert len(tracks) > 30, "Insufficient initial 3D feature associations"
    evidence = json.loads(args.old_evidence.read_text())
    rim = np.array(next(v["point_m"] for v in evidence["annotated_rim_evidence"]["landmarks"].values()
                        if v["accepted"]))
    capture = image(cap, args.anchor)
    observations = []
    flow = dict(winSize=(31, 31), maxLevel=4,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    for source in range(args.anchor + 1, args.holdout + 1):
        ok, capture = cap.read()
        if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != source + 1:
            raise ValueError(f"Incorrect source index F{source}")
        new = cv2.cvtColor(cv2.resize(capture, (w, h)), cv2.COLOR_BGR2GRAY)
        predicted, good_a, _ = cv2.calcOpticalFlowPyrLK(gray, new, tracks, None, **flow)
        backward, good_b, _ = cv2.calcOpticalFlowPyrLK(new, gray, predicted, None, **flow)
        keep = good_a.ravel().astype(bool) & good_b.ravel().astype(bool)
        keep &= np.linalg.norm(backward[:, 0] - tracks[:, 0], axis=1) < .7
        tracks, points = predicted[keep], points[keep]
        gray = new
        if not len(tracks):
            break
        fit = pnp(points, tracks[:, 0], K) if len(tracks) >= 30 else None
        if fit is None:
            continue
        rvec, tvec, n_inlier, n_test, error = fit
        rim_uv = cv2.projectPoints(rim.reshape(1, 3), rvec, tvec, K, None)[0].reshape(2) / ratio
        row = {
            "frame": source, "active_features": len(tracks), "train_inliers": n_inlier,
            "heldout_features": n_test, "heldout_median_px": float(error[0] / ratio),
            "heldout_p95_px": float(error[1] / ratio),
            "rim_uv": rim_uv.tolist(),
            "camera_center_m": (-cv2.Rodrigues(rvec)[0].T @ tvec).ravel().tolist(),
        }
        if source == args.holdout:
            mark = np.asarray(args.observed_rim_xy)
            row["rim_error_px"] = float(np.linalg.norm(mark - rim_uv))
            i = np.flatnonzero(exact == source).item()
            c2w = R @ atlas[i, :3, :3].T
            c0 = (R @ (-atlas[i, :3, :3].T @ atlas[i, :3, 3]) + origin) * scale
            pix = K @ (c2w.T @ (rim - c0))
            old = pix[:2] / pix[2] / ratio
            row["prior_rim_uv"] = old.tolist()
            row["prior_rim_error_px"] = float(np.linalg.norm(mark - old))
            for label, center, color in (("source mark", mark, (25, 245, 55)),
                                         ("temporal PnP", rim_uv, (230, 240, 30)),
                                         ("RAS prior", old, (50, 130, 255))):
                pt = tuple(np.int32(center))
                cv2.circle(capture, pt, 7, color, 2, cv2.LINE_AA)
                cv2.putText(capture, label, (pt[0] + 9, pt[1]), 0, .45, color, 1, cv2.LINE_AA)
            cv2.imwrite(str(args.out.with_suffix(".jpg")), capture)
        observations.append(row)
    result = {"anchor": args.anchor, "holdout": args.holdout,
              "scope": "Opaque static feature registration. This does not observe a slot interior.",
              "estimates": observations,
              "holdout_result": next((r for r in observations if r["frame"] == args.holdout), None)}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["holdout_result"], indent=2))


if __name__ == "__main__":
    main()
