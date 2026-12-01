"""Reproject the measured rack corner onto an exact post-lift source frame."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--frame", type=int, action="append", required=True)
    p.add_argument("--observed-corner", type=float, nargs=2,
                   help="Reviewer-marked front-left visible rack corner in one exact frame")
    a = p.parse_args()
    if a.observed_corner and len(a.frame) != 1:
        p.error("A reviewed corner must identify one source frame")
    data = json.loads(a.evidence.read_text())
    candidates = [q for q in data["annotated_rim_evidence"]["landmarks"].values() if q["accepted"]]
    if len(candidates) != 1:
        raise ValueError("A single verified visible-corner reference is required")
    objects = [candidates[0]["point_m"], data["tip_m"]]
    align = json.loads((a.episode / "full_video/ras/coordinate_alignment.json").read_text())
    gravity, origin = np.asarray(align["R"]), np.asarray(align["t"])
    mpu = json.loads((a.episode / "stage0-replay/stage0_provenance.json").read_text())["raw_RAS_scale_m_per_unit"]
    dense = np.load(a.episode / "paired-followup/dense_map/ras_dense_merged.npz", allow_pickle=False)
    ras, known, ext = dense["depth"], dense["source_frames"], dense["w2c"]
    k = dense["K_mean"]
    moge = a.episode / "paired-followup/moge_exact"
    meta = json.loads((moge / "export_metadata.json").read_text())
    depth_file = {int(row["source"][1:7]): row["output"] for row in meta["frames"]}
    cap = cv2.VideoCapture(data["source"])
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for frame in a.frame:
        stamp = np.flatnonzero(known == frame)
        if len(stamp) != 1 or frame not in depth_file:
            raise ValueError(f"F{frame} lacks exact RGB-D")
        i = int(stamp[0])
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, rgb = cap.read()
        if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
            raise ValueError(f"Incorrect decoded source frame F{frame}")
        h, w = rgb.shape[:2]
        nh, nw = ras[i].shape
        K = np.diag([w/nw, h/nh, 1.]) @ k
        rotation = gravity @ ext[i, :3, :3].T
        center = (gravity @ (-ext[i, :3, :3].T @ ext[i, :3, 3]) + origin) * mpu
        in_camera = (np.asarray(objects) - center) @ rotation
        projected = in_camera @ K.T
        uv = projected[:, :2] / projected[:, 2,None]
        row = dict(source_frame=frame, positions=[])
        if a.observed_corner:
            marked = np.asarray(a.observed_corner)
            row["reviewed_visible_corner_rgb_xy"] = marked.tolist()
            row["projected_vs_reviewed_corner_px"] = float(np.linalg.norm(marked-uv[0]))
            point = tuple(map(int, marked))
            cv2.circle(rgb, point, 10, (70,240,80), 3, cv2.LINE_AA)
            cv2.putText(rgb, "visible front-left rack edge", (point[0]-115, point[1]-23),
                        0, .7, (70,240,80), 2, cv2.LINE_AA)
        obs = cv2.imread(str(moge / "depth" / depth_file[frame]), cv2.IMREAD_UNCHANGED)
        for label, color, pixel, xyz in zip(("rack corner", "visible tube tip before pickup"),
                                            ((255,245,30),(225,25,230)), uv, in_camera):
            point = tuple(np.rint(pixel).astype(int))
            cv2.circle(rgb, point, 9, color, 3, cv2.LINE_AA)
            cv2.putText(rgb, label, (point[0]+15, point[1]+6), 0, .7, color, 2, cv2.LINE_AA)
            record = dict(label=label, source_rgb_xy=list(map(int, point)), projected_depth_mm=float(xyz[2]*1000))
            row["positions"].append(record)
            for name, region in (("ras_mm", ras[i] * mpu * 1000), ("moge_mm", obs)):
                x, y = np.rint(pixel*np.array(region.shape[::-1])/[w,h]).astype(int)
                nearby = region[max(y-3,0):y+4,max(x-3,0):x+4]
                nearby = nearby[(nearby > 0) & (nearby < 65535)]
                record[name] = np.quantile(nearby,[.1,.5,.9]).tolist() if len(nearby) else []
        rows.append(row)
        cv2.imwrite(str(a.out / f"source_F{frame}.jpg"), rgb)
    cap.release()
    print(json.dumps(rows, indent=2))
    (a.out / "depth.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
