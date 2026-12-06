"""Annotate authorized release rows on the matching mounted head video at its original FPS."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from check_release_prediction import inspect


def render(run, replay, output):
    report = inspect(run, replay)
    with (run / "head_visibility.csv").open() as stream:
        row_for_frame = {int(r["execution_frame"]): int(r["row"]) for r in csv.DictReader(stream)}
    camera = cv2.VideoCapture(str(run / "physics/robot_head.mp4"))
    width, height = report["image_wh"]
    if not camera.isOpened() or not report["rows"]:
        raise ValueError("Missing head camera video or authorized release rows")
    fps = camera.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width + 460, height))
    if not writer.isOpened():
        raise OSError(f"Cannot open {output}")
    try:
        for r in report["rows"]:
            camera.set(cv2.CAP_PROP_POS_FRAMES, row_for_frame[r["frame"]])
            ok, image = camera.read()
            if not ok or image.shape[:2] != (height, width):
                raise ValueError(f"Unusable head video frame {r['frame']}")
            panel = np.zeros((height, 460, 3), np.uint8)
            entries = [("endpoint IK / goal", report["predicted_head_goal_uv"], (0, 210, 255)),
                       ("measured head / goal", r["measured_head_goal_uv"], (255, 170, 0)),
                       ("measured head / object", r["measured_head_object_uv"], (0, 220, 90))]
            def label(msg, y, color=(240, 240, 240)):
                cv2.putText(panel, msg, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
            label(f"Authorized release  |  F{r['frame']}", 27)
            for i, (name, uv, color) in enumerate(entries):
                point = None if uv is None else tuple(int(round(x)) for x in uv)
                label(f"{name}: {point}", 65 + i * 32, color)
                if point is not None and 0 <= point[0] < width and 0 <= point[1] < height:
                    cv2.circle(image, point, 8-i*2, color, 1, cv2.LINE_AA)
            label(f"Segmented object: {r['visible_pixels']} px", 186)
            label(f"Endpoint vs measured head: {r['head_angle_difference_deg']:.1f} deg", 217)
            writer.write(np.concatenate((image, panel), axis=1))
    finally:
        writer.release()
        camera.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    render(a.run, a.replay, a.output)
