"""Render two wrist videos at common source frames with measured release events."""
import argparse
import csv
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


def frames(directory, start, end):
    with (directory / "contact_replay_frames.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    capture = cv2.VideoCapture(str(directory / "robot_wrist.mp4"))
    opened = False
    sequence = {}
    try:
        for row in rows:
            number = int(row["source_frame"])
            if number > end:
                break
            if number < start or row["terminal_hold"] == "True":
                continue
            if number in sequence:
                raise ValueError(f"Ambiguous source frame {number}")
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(row["replay_frame"]))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Missing video frame {number} in {directory}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image.thumbnail((382, 192))
            opened |= row["measured_opening"] == "True"
            sequence[number] = image, row["release_authorized"] == "True", opened
    finally:
        capture.release()
    if set(sequence) != set(range(start, end + 1)):
        raise ValueError(f"Incomplete source interval in {directory}")
    return sequence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels", nargs=2, default=["A", "B"])
    parser.add_argument("--frames", nargs=2, type=int, required=True)
    args = parser.parse_args()
    start, end = args.frames
    if start > end:
        parser.error("source interval must increase")
    runs = [frames(path, start, end) for path in (args.left, args.right)]
    pictures = []
    for number in range(start, end + 1):
        canvas = Image.new("RGB", (768, 253), "#101820")
        draw = ImageDraw.Draw(canvas)
        for i, (label, run) in enumerate(zip(args.labels, runs)):
            image, authorized, opened = run[number]
            x = 384 * i
            canvas.paste(image, (x + (384 - image.width) // 2, 26))
            draw.text((x + 8, 6), f"{label}   |   source F{number}", fill="white")
            status = f"Support authorized: {('no', 'YES')[authorized]}   |   Open seen in clip: {('no', 'YES')[opened]}"
            draw.text((x + 8, 222), status, fill="#8bebb0" if opened else "#ffd593")
        pictures.append(canvas)
    pictures[0].save(args.output, save_all=True, append_images=pictures[1:], duration=130, loop=0)
