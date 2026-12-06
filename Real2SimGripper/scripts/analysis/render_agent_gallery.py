#!/usr/bin/env python3
"""Make short evidence previews from saved source media and verified reports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import h5py
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np


def video_frames(path, item):
    if path.suffix == ".gif":
        with Image.open(path) as reader:
            for i in range(0, reader.n_frames, max(1, reader.n_frames // 32)):
                reader.seek(i)
                yield i, reader.convert("RGB")
        return
    if path.suffix == ".hdf5":
        with h5py.File(path) as episode, TemporaryDirectory() as temp:
            copy = Path(temp) / "head.mp4"
            copy.write_bytes(episode["media/robot_head/mp4_bytes"][:].tobytes())
            yield from video_frames(copy, item)
        return
    reader = cv2.VideoCapture(str(path))
    try:
        begin = item.get("start", 0)
        end = min(item.get("stop", int(reader.get(cv2.CAP_PROP_FRAME_COUNT))),
                  int(reader.get(cv2.CAP_PROP_FRAME_COUNT)))
        assert end > begin, path
        for i in sorted(set(np.linspace(begin, end-1, min(32, end-begin)).astype(int))):
            reader.set(cv2.CAP_PROP_POS_FRAMES, i)
            decoded, frame = reader.read()
            assert decoded, (path, i)
            yield i, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        reader.release()


def make_preview(root, item, out):
    title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    font = ImageFont.truetype("DejaVuSans.ttf", 13)
    path = root / item["media"]
    evidence = root / item["evidence"]
    metrics = {}
    if "frame_metrics" in item:
        with (root / item["frame_metrics"]).open() as stream:
            for row in csv.DictReader(stream):
                metrics.setdefault(int(row["official_source_frame"]), {})[row["hand_side"]] = float(row["mpjpe21_frame_mm"])
    frames = []
    for i, picture in video_frames(path, item):
        canvas = Image.new("RGB", (472, 318), "#18212e")
        draw = ImageDraw.Draw(canvas)
        color = "#b8e7c8" if item["case"] == "success" else "#ffcbad"
        draw.text((10, 7), f"A{item['agent']}  {item['title']}", fill=color, font=title_font)
        picture = ImageOps.contain(picture, (472, 244), Image.Resampling.LANCZOS)
        canvas.paste(picture, ((472-picture.width)//2, 29+(244-picture.height)//2))
        detail = item["detail"]
        if i in metrics:
            v = metrics[i]
            detail = f"Source F{i} | left {v['left']:.1f}, right {v['right']:.1f} mm mean joint error"
        draw.text((10, 278), detail, fill="white", font=font)
        draw.text((10, 297), item["scope"], fill="#d4e0f0", font=font)
        frames.append(canvas)
    assert len(frames) >= 2, path
    destination = out / f"agent{item['agent']}" / (item["case"] + ".gif")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=145, loop=0, optimize=True)
    with Image.open(destination) as reread:
        assert reread.n_frames > 1, destination
        frame_count = reread.n_frames
    digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(output=destination.relative_to(root).as_posix(), frames=frame_count,
                media_sha256=digest(path), evidence_sha256=digest(evidence), gif_sha256=digest(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "outputs/showcase/agents"
    cases = json.loads((out / "SOURCES.json").read_text())
    summary = [make_preview(root, case, out) for case in cases]
    (out / "VERIFIED.json").write_text(json.dumps(summary, indent=2) + "\n")
    overview = Image.new("RGB", (720, 244 * 6), "#18212e")
    for item, check in zip(cases, summary, strict=True):
        with Image.open(root / check["output"]) as clip:
            clip.seek(clip.n_frames // 2)
            tile = clip.convert("RGB").resize((356, 240), Image.Resampling.LANCZOS)
        col = 0 if item["case"] == "success" else 1
        overview.paste(tile, (4 + col * 360, (item["agent"] - 1) * 244))
    overview.save(out / "contact-sheet.png")


if __name__ == "__main__":
    main()
