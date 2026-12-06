#!/usr/bin/env python3
"""Make one complete review MP4 from paired preflight and physical renders."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import imageio.v2 as imageio
import numpy as np


LAYOUTS = (
    ("STAGE 0 | BILATERAL KINEMATIC PREFLIGHT",
     ("stage0_0_replay.mp4", "stage0_0_head.mp4", "stage0_0_wrist.mp4")),
    ("STAGE 2 | CONTINUOUS PHYSICS AND SETTLING",
     ("source_and_sim.mp4", "robot_head.mp4", "robot_wrist.mp4")),
)


def panel(canvas, image, caption, x, y, width, height):
    cv2.putText(canvas, caption, (x + 14, y + 25), cv2.FONT_HERSHEY_SIMPLEX,
                .68, (230, 230, 230), 1, cv2.LINE_AA)
    scale = min((width - 20) / image.shape[1], (height - 37) / image.shape[0])
    w, h = round(image.shape[1] * scale), round(image.shape[0] * scale)
    x += (width - w) // 2
    y += 35 + (height - 37 - h) // 2
    canvas[y:y+h, x:x+w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


def phase(writer, phase_title, names, before, after, fps, labels):
    with ExitStack() as stack:
        readers, counts = [], []
        for folder in (before, after):
            streams = []
            for name in names:
                path = folder / name
                video = cv2.VideoCapture(str(path))
                stack.callback(video.release)
                n = round(video.get(cv2.CAP_PROP_FRAME_COUNT))
                rate = video.get(cv2.CAP_PROP_FPS)
                if not video.isOpened() or n < 1 or not np.isclose(rate, fps, atol=.01):
                    raise ValueError(f"Expected a readable {fps:g} Hz clip: {path}")
                streams.append((video, n, path))
            if len({length for _, length, _ in streams}) != 1:
                raise ValueError(f"Views have different timeline lengths in {folder}")
            readers.append(streams)
            counts.append(streams[0][1])
        last_images = [None, None]
        for row in range(max(counts)):
            canvas = np.full((1000, 1920, 3), (23, 29, 40), dtype=np.uint8)
            cv2.putText(canvas, f"{phase_title}  |  CONTROL ROW {row:03d}", (16, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, .84, (250, 250, 250), 2, cv2.LINE_AA)
            for side, label in enumerate(labels):
                ended = row >= counts[side]
                if not ended:
                    images = []
                    for video, _, path in readers[side]:
                        ok, frame = video.read()
                        if not ok:
                            raise ValueError(f"Early EOF at control row {row}: {path}")
                        images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    last_images[side] = images
                main, head, wrist = last_images[side]
                x = 960 * side
                note = "  |  LAST FRAME HELD" if ended else ""
                panel(canvas, main, f"{label}  |  SOURCE + FOUR VIEWS{note}", x, 54, 960, 480)
                panel(canvas, head, f"{label}  |  HEAD CAMERA", x, 548, 480, 440)
                panel(canvas, wrist, f"{label}  |  RIGHT WRIST CAMERA", x + 480, 548, 480, 440)
            writer.append_data(canvas)
        for streams in readers:
            for video, _, path in streams:
                if video.read()[0]:
                    raise ValueError(f"Clip has more decodable frames than declared: {path}")
        return counts


def compose(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        video = Path(work) / "review.mp4"
        with imageio.get_writer(video, fps=args.fps, codec="libx264",
                                quality=7, macro_block_size=2, ffmpeg_params=[
                                    "-threads", "2", "-movflags", "+faststart"]) as writer:
            counts = [phase(writer, title + (" | SHARED INPUT" if before == after else ""),
                            names, before, after, args.fps, (args.label_a, args.label_b))
                      for (title, names), (before, after) in zip(LAYOUTS, (
                          (args.preflight_a, args.preflight_b), (args.physics_a, args.physics_b)))]
        video.replace(args.output)
    print(f"Preflight / physics frame counts for A and B: {counts}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("preflight_a", "preflight_b", "physics_a", "physics_b", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--fps", type=float, default=15.)
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    compose(parser.parse_args())
