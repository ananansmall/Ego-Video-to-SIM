#!/usr/bin/env python3
"""HOT3D 专用：左源片 + 右「运动学面板」合成视频。

HOT3D trace（hot3d-ik）只含固定台架右臂 IK/FK 输出，无物理动力学：trace 的
actual_pad/actual_object 在本面板一律标为 KINEMATIC FK（红线=运动学 FK 指垫中心），
物理实测栏保持缺失并在画面 MISSING 行列出；不得冒充实测。布局与
scripts/render_source_and_sim.py 相同（左 405x720 contain、右 960x720）。
用法：render_kinematic_panel.py SOURCE.mp4 TRACE.npz OUT.mp4 [--full]
"""
import sys

import cv2
import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

source_path, trace_path, out_path = sys.argv[1:4]
full = "--full" in sys.argv

T = np.load(trace_path, allow_pickle=False)
rows = np.asarray(T["source_frames"], int)
sim_time = np.asarray(T["sim_time_s"], float)
steps = np.asarray(T["physics_substeps"], int) if "physics_substeps" in T.files else None
fps = float(T["playback_fps"])
pad = np.asarray(T["actual_pad"], float).reshape(len(rows), 4, 4)
obj = np.asarray(T["actual_object"], float).reshape(len(rows), 4, 4)

reader = iio.get_reader(source_path)
src_meta = reader.get_meta_data()
src_frames = []
cache_n = len(rows)
all_src = list(reader.iter_data())
for k, f in enumerate(rows):
    src_frames.append(Image.fromarray(all_src[int(f)]))
reader.close()

small = ImageFont.truetype("DejaVuSans.ttf", 15)
tiny = ImageFont.truetype("DejaVuSans.ttf", 12)
header = ImageFont.truetype("DejaVuSans.ttf", 20)

writer = iio.get_writer(out_path, fps=fps, macro_block_size=8, quality=8)
for k in range(len(rows)):
    canvas = Image.new("RGB", (1384, 776), (18, 22, 29))
    orig = src_frames[k]
    w, h = orig.size
    scale = min(405 / w, 720 / h)
    orig = orig.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
    canvas.paste(orig, ((408 - orig.width) // 2, 40 + (720 - orig.height) // 2))

    panel = Image.new("RGB", (960, 720), (24, 27, 33))
    d = ImageDraw.Draw(panel)
    d.text((width // 2 - 310, 12) if (width := 960) else (0, 0),
           "KINEMATIC FK PANEL  -  NO PHYSICS MEASUREMENT", fill=(235, 90, 80), font=small)
    d.text((width // 2 - 330, 34),
           "HOT3D trace = fixed-base right-arm IK/FK only; pad/object poses are kinematic FK, not measured physics",
           fill=(235, 90, 80), font=tiny)
    box_x, box_y, box_w, box_h = 40, 62, 880, 520
    d.rectangle((box_x, box_y, box_x + box_w, box_y + box_h), outline=(70, 76, 86))
    pts_pad = pad[:, [0, 1], 3]
    pts_obj = obj[:, [0, 1], 3]
    allp = np.concatenate([pts_pad, pts_obj])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    span = np.maximum(hi - lo, 0.02) * 1.15
    lo = (lo + hi) / 2 - span / 2
    scale2 = min((box_w - 40) / span[0], (box_h - 40) / span[1])
    origin = np.array([box_x + box_w / 2, box_y + box_h / 2])
    for pts, color, width in ((pts_pad, (235, 60, 50), 3), (pts_obj, (255, 190, 60), 3)):
        pix = origin + (pts - lo) * [scale2, -scale2]
        d.line([tuple(p) for p in pix], fill=color, width=width)
    for pts, color in ((pts_pad, (235, 60, 50)), (pts_obj, (255, 190, 60))):
        p = origin + (pts[k] - lo) * [scale2, -scale2]
        d.ellipse((p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6), outline=color, width=3)
    d.text((box_x, box_y + box_h + 8), "world X-Y (m, fixture coordinates) - KINEMATIC FK, not measured physics",
           fill=(160, 166, 176), font=tiny)
    d.text((box_x, box_y + box_h + 24),
           "red = kinematic FK pad center   yellow = annotated/kinematic object   "
           "(no measured-physics axis exists)", fill=(203, 211, 222), font=tiny)
    missing = ["measured pad poses (actual_pad is kinematic FK)",
               "physics run / measured object dynamics (no physics replay for HOT3D)",
               "commanded_pad axis (kinematic package has no issued commands)",
               "contacts / support loads / release events (no physics substeps recorded)"]
    for i, note in enumerate(missing):
        d.text((box_x, 660 - 16 * i), f"MISSING: {note}", fill=(235, 90, 80), font=tiny)

    canvas.paste(panel, (416, 40))
    dd = ImageDraw.Draw(canvas)
    dd.text((12, 9), "SOURCE VIDEO", fill=(242, 244, 247), font=header)
    dd.text((424, 9), "KINEMATIC PANEL (NOT A SIM RENDER)", fill=(235, 90, 80), font=header)
    phys_start = float(sim_time[k] - (steps[k] / 250.0 if steps is not None else 0.0))
    dd.text((1180, 11), f"F{int(rows[k]):03d}  sim {phys_start:05.2f}s  [kinematic]", fill=(203, 211, 222), font=small)
    writer.append_data(np.asarray(canvas))
writer.close()
print(f"wrote {len(rows)} frames @ {fps} fps -> {out_path}")
