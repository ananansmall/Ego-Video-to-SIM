"""Report both observed source hands against the same-frame bottle silhouette."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ef3r", type=Path)
    p.add_argument("sam3", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--track-id", type=int, required=True)
    a = p.parse_args()
    data = torch.load(a.ef3r, map_location="cpu", weights_only=True, mmap=True)
    video = Path(json.loads((a.sam3 / "frames.json").read_text())["source"]).resolve()
    if video != Path(data["video_path"]).resolve():
        raise ValueError("Hand and bottle observations refer to different source videos")
    ids = {int(frame): row for row, frame in enumerate(np.asarray(data["source_frame_indices"]))}
    valid = np.asarray(data["hand_metric_valid_full"], bool) & ~np.asarray(data["hand_missing_fill_full"], bool)
    camera_ok = np.asarray(data["hand_projection_K_valid_full"], bool)
    j3 = np.asarray(data["hand_joint_xyz_metric_full"], float)
    intrinsic = np.asarray(data["hand_projection_K_full"], float)
    mh,mw = data["image_size_hw"]
    rows = []
    with (a.sam3 / "tracks.csv").open() as s:
        for m in csv.DictReader(s):
            f = int(m["source_frame"])
            if f not in ids or int(m["track_id"]) != a.track_id:
                continue
            mask = cv2.imread(str(a.sam3 / m["mask"]), cv2.IMREAD_GRAYSCALE)>0
            h,w = mask.shape
            distance = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)
            i = ids[f]
            K = np.diag([w/mw,h/mh,1]) @ intrinsic[i]
            sample = dict(source_frame=f)
            for side,n in (("left",0),("right",1)):
                points = j3[i,n,[4,8,12,16,20]]
                projected = points @ K.T
                z = projected[:,2]
                if valid[i,n] and camera_ok[i] and np.isfinite(projected).all() and np.all(z>.01):
                    u = np.rint(projected[:,:2]/z[:,None]).astype(int)
                    inside = (u[:,0]>=0)&(u[:,0]<w)&(u[:,1]>=0)&(u[:,1]<h)
                    pixels = u[inside]
                    d = distance[pixels[:,1],pixels[:,0]]
                    sample[side] = dict(on_screen_tips=len(d), nearest_tip_px=float(d.min()) if len(d) else None,
                                        near_two_tip_px=np.sort(d)[:2].tolist())
                else:
                    sample[side] = dict(on_screen_tips=0, nearest_tip_px=None, near_two_tip_px=[])
            rows.append(sample)
    a.output.write_text(json.dumps(rows,indent=2)+"\n")
    print(f"{len(rows)} exact bottle masks with left/right source hand evidence")


if __name__=="__main__":
    main()
