"""Inspect the rack corner after release and through source-video regrasp."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    capture = cv2.VideoCapture(plan["source"])
    fps = capture.get(cv2.CAP_PROP_FPS)
    events = {w["event_type"]: w["source_frames"] for w in plan["interactions"]}
    release_boundary = max(events["carry_continuation"])
    regrasp_boundary = min(events["regrasp_candidate"])
    rows = []
    for event, start, span in (("withdrawal", release_boundary, .6), ("regrasp", regrasp_boundary, 1.6)):
        line = []
        indices = np.unique(np.rint(start + np.linspace(0, span * fps, 8)).astype(int))
        for frame in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
            ok, rgb = capture.read()
            if not ok or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame+1:
                raise ValueError(f"Failed exact source read for {frame}")
            h, w = rgb.shape[:2]
            hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
            cyan = cv2.inRange(hsv, (75, 52, 55), (105, 255, 255))
            cyan = cv2.morphologyEx(cyan, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
            count, _, areas, _ = cv2.connectedComponentsWithStats(cyan)
            if count > 1:
                x,y,bw,bh,n = areas[1+np.argmax(areas[1:,4])]
                if n >= 500:
                    rgb = rgb[max(0,y-150):min(h,y+bh+100),max(0,x-180):min(w,x+bw+120)]
            tile = cv2.resize(rgb, (480,320), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"{event} F{frame}", (10, 21), cv2.FONT_HERSHEY_SIMPLEX,
                        .62, (246,246,246), 2, cv2.LINE_AA)
            line.append(tile)
        if len(line) != 8:
            raise ValueError("Need eight source rows per interval")
        rows.extend(np.hstack(line[i:i+4]) for i in (0,4))
    capture.release()
    cv2.imwrite(str(a.out), np.vstack(rows))


if __name__ == "__main__":
    main()
