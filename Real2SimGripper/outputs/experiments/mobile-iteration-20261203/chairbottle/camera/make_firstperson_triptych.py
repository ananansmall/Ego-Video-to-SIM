#!/usr/bin/env python3
"""Compose a row-aligned source/simulation/R1-head GIF without cropping the sensor views."""
import argparse
import csv
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

def draw_text(image, text, x, y, color=(245, 245, 245), scale=0.45, thickness=1):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-gif", type=Path, required=True)
    parser.add_argument("--start-row", type=int, default=150)
    parser.add_argument("--end-row", type=int, default=180)
    parser.add_argument("--fps", type=float, default=8.0)
    args = parser.parse_args()

    root = args.repo_root.resolve()
    episode = root / "outputs/experiments/chairbottle-episode-20261202/chairbottle"
    source_path = root / "inputs/frozen/chairbottle/chairbottle.mp4"
    sim_path = episode / "source_camera_sim.mp4"
    head_path = episode / "robot_head.mp4"
    status_path = episode / "evidence/source_camera_sim_frames.csv"
    with status_path.open(newline="") as f:
        status = {int(row["sim_video_frame"]): row for row in csv.DictReader(f)}

    if args.start_row < 0 or args.end_row < args.start_row:
        raise ValueError("Invalid row interval")
    rows = range(args.start_row, args.end_row + 1)
    if any(row not in status for row in rows):
        raise ValueError("Requested execution row is absent from the video mapping")
    if args.end_row > 591:
        raise ValueError("Rows after F591 have no original source-video frame")

    readers = [imageio.get_reader(str(p)) for p in (source_path, sim_path, head_path)]
    try:
        source_first, sim_first, head_first = [r.get_data(args.start_row) for r in readers]
        content_h = sim_first.shape[0]
        if sim_first.shape[:2] != (688, 384):
            raise ValueError(f"Expected source-camera sim frame 384x688, got {sim_first.shape[1]}x{sim_first.shape[0]}")
        if head_first.shape[:2] != (270, 480):
            raise ValueError(f"Expected native R1 head frame 480x270, got {head_first.shape[1]}x{head_first.shape[0]}")
        source_w = round(source_first.shape[1] * content_h / source_first.shape[0])
        if source_w < 1:
            raise ValueError("Invalid source-video dimensions")
        panel_widths = (source_w, sim_first.shape[1], head_first.shape[1])
        total_w = sum(panel_widths)
        top_h, label_h, footer_h = 32, 30, 58
        total_h = top_h + label_h + content_h + footer_h
        body_y = top_h + label_h
        output_frames = []

        for row in rows:
            source_frame = int(status[row]["source_frame"])
            if source_frame < 0:
                raise ValueError(f"No source-video frame for execution row {row}")
            src = readers[0].get_data(source_frame)
            sim = readers[1].get_data(row)
            head = readers[2].get_data(row)
            if sim.shape[:2] != (688, 384) or head.shape[:2] != (270, 480):
                raise ValueError(f"Unexpected camera frame dimensions at row {row}")
            src_w = round(src.shape[1] * content_h / src.shape[0])
            src = cv2.resize(src, (src_w, content_h), interpolation=cv2.INTER_AREA)

            canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
            canvas[:top_h] = (20, 24, 32)
            draw_text(canvas, f"CHAIRBOTTLE / FROZEN A / ROW-ALIGNED INSPECTION F{args.start_row}-F{args.end_row} / {args.fps:g} FPS",
                      10, 22, scale=0.50)
            x0 = 0
            for width in panel_widths:
                canvas[top_h:body_y, x0:x0 + width] = (52, 60, 72)
                x0 += width

            labels = [
                (f"ORIGINAL SOURCE / F{source_frame}", (52, 60, 72)),
                (f"SOURCE-CAMERA SIM / F{row}", (52, 60, 72)),
                (f"R1 HEAD SIM / ROW F{row}", (52, 60, 72)),
            ]
            middle = status[row]
            if int(middle["registered_view"]):
                middle_status = "REGISTERED"
                middle_color = (35, 105, 55)
            else:
                held = middle["held_from_source_frame"]
                middle_status = f"HELD FROM F{held}"
                middle_color = (135, 45, 35)
            labels[1] = (f"SOURCE-CAMERA SIM / F{row} / {middle_status}", middle_color)
            x0 = 0
            for width, (label, color) in zip(panel_widths, labels):
                canvas[top_h:body_y, x0:x0 + width] = color
                draw_text(canvas, label, x0 + 8, top_h + 20, scale=0.40)
                x0 += width

            x0 = 0
            canvas[body_y:body_y + content_h, x0:x0 + src.shape[1]] = src
            x0 += panel_widths[0]
            canvas[body_y:body_y + content_h, x0:x0 + sim.shape[1]] = sim
            x0 += panel_widths[1]
            # Preserve the full 480x270 head-camera image at native size; letterbox it vertically.
            y_head = body_y + (content_h - head.shape[0]) // 2
            canvas[y_head:y_head + head.shape[0], x0:x0 + head.shape[1]] = head

            footer_y = body_y + content_h
            canvas[footer_y:] = (20, 24, 32)
            draw_text(canvas, "Wood chair: release authorized F166 | measured gripper open F173 | retreat clear F178.",
                      10, footer_y + 20, scale=0.42)
            draw_text(canvas, "R1 head sim uses installed pose; native 480x270, full frame (no crop/zoom); frozen A bottle mask = 0/637 rows.",
                      10, footer_y + 43, scale=0.42)
            output_frames.append(canvas)

        args.output_gif.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(args.output_gif), output_frames, format="GIF",
                       duration=1000.0 / args.fps, loop=0)
        print(f"wrote {args.output_gif}")
        print(f"rows={args.start_row}-{args.end_row} frames={len(output_frames)} nominal_duration_s={len(output_frames)/args.fps:.3f}")
        print(f"dimensions={total_w}x{total_h}; head frame retained at native 480x270")
    finally:
        for reader in readers:
            reader.close()

if __name__ == "__main__":
    main()
