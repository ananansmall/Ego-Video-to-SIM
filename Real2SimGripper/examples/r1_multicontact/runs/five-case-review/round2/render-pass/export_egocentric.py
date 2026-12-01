#!/usr/bin/env python3
"""按 trace 物理时钟导出独立机身第一视角（源相机原帧序列）MP4。

逐行取 trace source_frames 指向的原始源帧，输出帧率=trace playback_fps
（物理时钟回放，半速样本即半速播放），不重定时。每帧盖源帧号与物理时间戳。
用法：export_egocentric.py SOURCE.mp4 TRACE.npz OUT.mp4 [--title TEXT]
"""
import sys

import cv2
import numpy as np

trace = np.load(sys.argv[2], allow_pickle=False)
rows = np.asarray(trace["source_frames"], int)
sim_time = np.asarray(trace["sim_time_s"], float)
steps = np.asarray(trace["physics_substeps"], int)
fps = float(trace["playback_fps"])
source_path, out_path = sys.argv[1], sys.argv[3]
title = sys.argv[sys.argv.index("--title") + 1] if "--title" in sys.argv else "EGOCENTRIC BODY CAMERA (source video)"

reader = cv2.VideoCapture(source_path)
cache = {}


def frame_at(i):
    if i not in cache:
        reader.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = reader.read()
        if not ok:
            raise RuntimeError(f"cannot decode source frame {i}")
        if len(cache) > 2:
            cache.pop(next(iter(cache)))
        cache[i] = f
    return cache[i]


writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                         tuple(frame_at(int(rows[0])).shape[1::-1]))
n = 0
for k, src in enumerate(rows):
    img = frame_at(int(src)).copy()
    phys_start = float(sim_time[k] - steps[k] / 250.0)
    cv2.putText(img, f"F{int(src):04d}  sim {phys_start:06.2f}s", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, title, (12, img.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2, cv2.LINE_AA)
    writer.write(img)
    n += 1
writer.release()
reader.release()
print(f"wrote {n} frames @ {fps} fps -> {out_path}")
