#!/usr/bin/env python3
"""Compose the source video at left and a frame-matched 2x2 sim render at right.

With --trace the composition follows the runner's own trace (multicontact_trace.npz
or exec_trace.npz, read by field): source rows map to original video frames via
source_time_frames when present (otherwise the trace source_frames), and the
stamp shows the physical simulation clock (sim_time_s, or physics_substeps*dt).
The output frame rate defaults to the trace playback_fps so a half-speed replay
plays back at the physical clock instead of a re-timed fake rate.  Without a
matching sim render, --sim may be omitted and the right panel becomes the trace
data panel, clearly watermarked as such (it never stands in for a sim render).
"""
import argparse
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from replay_timing import source_time_map


def frame_stream(path):
    if path.suffix.lower() == ".gif":
        with Image.open(path) as gif:
            for i in range(gif.n_frames):
                gif.seek(i)
                yield gif.convert("RGB")
    else:
        with imageio.get_reader(path) as reader:
            for frame in reader:
                yield Image.fromarray(frame)


def mapped_source_images(source, frames):
    decoded = iter(frame_stream(source))
    index = -1
    for frame in frames:
        while index < frame:
            image = next(decoded)
            index += 1
        yield image


def read_trace_fields(trace):
    """Field-based trace read shared by both trace layouts."""
    with np.load(trace, allow_pickle=False) as data:
        rows = np.asarray(data['source_frames'])
        source_times = source_time_map(data, rows)
        if source_times is None:
            source_times = rows.astype(float)
        if 'sim_time_s' in data:
            sim_times = np.asarray(data['sim_time_s'], float)
            clock = 'sim_time_s'
        elif 'physics_substeps' in data and 'dt' in data:
            sim_times = np.cumsum(data['physics_substeps']) * float(data['dt'])
            clock = 'physics_substeps*dt'
        else:
            sim_times = None
            clock = None
        playback_fps = float(data['playback_fps']) if 'playback_fps' in data else None
        plot_fields = ("actual_pad", "source_pad", "target_pad", "actual_object", "target_object")
        fields = {key: np.asarray(data[key]) for key in plot_fields if key in data}
    if sim_times is not None and (sim_times.shape != source_times.shape or not np.isfinite(sim_times).all()
                                  or np.any(np.diff(sim_times) <= 0)):
        raise ValueError('Simulation times must align with the replay rows and be strictly increasing')
    return source_times, sim_times, clock, playback_fps, fields


def panel_xy(fields, key_a, key_b):
    """Points for an XY plot in trace world coordinates; None when the field is absent."""
    if key_a not in fields:
        return None
    poses = np.asarray(fields[key_a], float).reshape(len(fields[key_a]), 4, 4)
    pts = poses[:, [0, 1], 3]
    if key_b is not None and key_b in fields:
        ref = np.asarray(fields[key_b], float).reshape(len(fields[key_b]), 4, 4)
        return pts, ref[:, [0, 1], 3]
    return pts, None


def draw_data_panel(size, fields, index, missing_notes):
    """Per-frame trace data panel used when no sim render exists for this trace."""
    width, height = size
    image = Image.new("RGB", size, (24, 27, 33))
    draw = ImageDraw.Draw(image)
    small = ImageFont.truetype("DejaVuSans.ttf", 13)
    tiny = ImageFont.truetype("DejaVuSans.ttf", 11)
    draw.text((width // 2 - 260, 12), "TRACE DATA PANEL  -  NO SIM RENDER", fill=(235, 90, 80), font=small)
    draw.text((width // 2 - 262, 32), "sapien render unavailable for this trace on this host", fill=(160, 166, 176), font=tiny)
    box_x, box_y, box_w, box_h = 40, 60, width - 80, height - 130
    draw.rectangle((box_x, box_y, box_x + box_w, box_y + box_h), outline=(70, 76, 86))
    pad_plot = panel_xy(fields, 'actual_pad', 'source_pad' if 'source_pad' in fields else 'target_pad')
    obj_plot = panel_xy(fields, 'actual_object', 'target_object' if 'target_object' in fields else None)
    series = [(pts, color, label) for pts, color, label in
              ((pad_plot[0] if pad_plot else None, (235, 60, 50), 'measured pad (red)'),
               (pad_plot[1] if pad_plot else None, (40, 200, 120), 'pair/command pad ref (green)'),
               (obj_plot[0] if obj_plot else None, (255, 190, 60), 'measured object (yellow)'),
               (obj_plot[1] if obj_plot else None, (90, 140, 255), 'annotated object ref (blue)'))]
    series = [(pts, color, label) for pts, color, label in series if pts is not None]
    if not series:
        draw.text((box_x + 20, box_y + 20), "no measured pad/object poses in the trace (missing field)",
                  fill=(235, 90, 80), font=small)
    else:
        all_pts = np.concatenate([pts for pts, _, _ in series])
        lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
        span = np.maximum(hi - lo, 0.02) * 1.15
        lo = (lo + hi) / 2 - span / 2
        scale = min((box_w - 40) / span[0], (box_h - 40) / span[1])
        origin = np.array([box_x + box_w / 2, box_y + box_h / 2])
        for pts, color, _ in series:
            pix = origin + (pts - lo) * [scale, -scale]
            draw.line([tuple(p) for p in pix], fill=color, width=2)
        for pts, color, _ in series[:2]:
            pix = origin + (pts[index] - lo) * [scale, -scale]
            draw.ellipse((pix[0] - 5, pix[1] - 5, pix[0] + 5, pix[1] + 5), fill=color)
    draw.text((box_x, box_y + box_h + 8), "world X-Y (m, trace coordinates)", fill=(160, 166, 176), font=tiny)
    legend = "  ".join(f"{label}" for _, _, label in series) or "no series"
    draw.text((box_x, box_y + box_h + 24), legend, fill=(203, 211, 222), font=tiny)
    for k, note in enumerate(missing_notes[:4]):
        draw.text((box_x, height - 36 - 16 * k), f"MISSING: {note}", fill=(235, 90, 80), font=tiny)
    return image


def compose(source, simulation, output, panels, fps, source_start=0, source_stop=None,
            trace=None, playback_fps=None):
    with imageio.get_reader(source) as video:
        source_frames = video.count_frames()
        source_fps = float(video.get_meta_data()["fps"])
    if fps is None:
        fps = source_fps
    if abs(fps - source_fps) > 0.001:
        raise ValueError("Source fps must match the original video")
    source_times, sim_times, clock, trace_playback_fps, fields = None, None, None, None, {}
    if trace is not None:
        source_times, sim_times, clock, trace_playback_fps, fields = read_trace_fields(trace)
        source_rows = np.floor(source_times + 1e-8).astype(int)
        if source_start == 0 and source_stop is None:
            # Follow the trace: compose exactly the rows the replay measured.
            source_start, source_stop = int(source_rows[0]), int(source_rows[-1]) + 1
    if source_stop is None:
        source_stop = source_frames
    if not 0 <= source_start < source_stop <= source_frames:
        raise ValueError("Source frame range is outside the video")
    if playback_fps is None and trace_playback_fps is not None:
        # Physical-clock playback (e.g. half-speed replays), not a re-timed rate.
        playback_fps = trace_playback_fps
    if simulation is not None:
        sim_frames = frame_stream(simulation)
        source_images = islice(frame_stream(source), source_start, source_stop)
    else:
        if trace is None:
            raise ValueError('--sim is required unless --trace provides the data panel')
        sim_frames = None
        source_images = mapped_source_images(source, source_rows)
    if trace is not None:
        if sim_times is None:
            print("WARNING: trace has no physical clock field (sim_time_s or physics_substeps+dt); "
                  "stamps will mark sim time as MISSING")
        if source_rows[0] < source_start or source_rows[-1] >= source_stop:
            raise ValueError('Mapped source frame is outside the requested video range')
        source_images = mapped_source_images(source, source_rows)
    header = ImageFont.truetype("DejaVuSans.ttf", 20)
    tag = ImageFont.truetype("DejaVuSans.ttf", 15)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".compose-") as scratch:
        intermediate = Path(scratch) / output.name
        render_frames(source_images, sim_frames, intermediate, panels, fps,
                      source_start, source_stop, header, tag, source_times, sim_times, playback_fps,
                      fields, clock)
        intermediate.replace(output)


def render_frames(source_images, sim_frames, output, panels, fps, source_start, source_stop, header, tag,
                  source_times=None, sim_times=None, playback_fps=None, fields=None, clock=None):
    frames_written = 0
    fields = fields or {}
    missing_notes = []
    if clock is None:
        missing_notes.append("physical clock (sim_time_s / physics_substeps+dt)")
    if 'actual_pad' not in fields:
        missing_notes.append("measured pad poses (actual_pad)")
    if 'actual_object' not in fields:
        missing_notes.append("measured object poses (actual_object)")
    with imageio.get_writer(output, fps=playback_fps or fps, macro_block_size=8, quality=8) as writer:
        for i, orig in enumerate(source_images, start=source_start):
            if sim_frames is not None:
                sim = next(sim_frames, None)
                if sim is None:
                    raise ValueError(f"Simulation ended before source frame {i}")
            else:
                sim = draw_data_panel((960, 720), fields, frames_written, missing_notes)
            canvas = Image.new("RGB", (1384, 776), (18, 22, 29))
            orig = ImageOps.contain(orig, (405, 720), Image.Resampling.LANCZOS)
            canvas.paste(orig, ((408 - orig.width) // 2, 40 + (720 - orig.height) // 2))
            canvas.paste(sim.resize((960, 720), Image.Resampling.LANCZOS), (416, 40))
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 9), "SOURCE VIDEO", fill=(242, 244, 247), font=header)
            draw.text((424, 9), "ROBOT SIMULATION" if sim_frames is not None else "TRACE DATA PANEL",
                      fill=(242, 244, 247) if sim_frames is not None else (235, 90, 80), font=header)
            if source_times is None:
                stamp = f"F{i:03d}   {i / fps:05.2f}s"
            elif sim_times is None:
                source_time = source_times[frames_written]
                stamp = f"F{int(source_time + 1e-8):03d}  sim time MISSING"
            else:
                source_time = source_times[frames_written]
                stamp = f"F{int(source_time + 1e-8):03d}  sim {sim_times[frames_written]:05.2f}s"
            draw.text((1180, 11), stamp, fill=(203, 211, 222), font=tag)
            for name, (x, y) in zip(panels, ((416, 40), (896, 40), (416, 400), (896, 400))):
                if not name:
                    continue
                size = draw.textbbox((0, 0), name, font=tag)[2]
                draw.rectangle((x + 5, y + 5, x + size + 17, y + 28), fill=(20, 24, 31))
                draw.text((x + 11, y + 7), name, fill=(243, 246, 250), font=tag)
            writer.append_data(np.asarray(canvas))
            frames_written += 1
        expected = source_stop - source_start if source_times is None else len(source_times)
        if frames_written != expected or (sim_frames is not None and next(sim_frames, None) is not None):
            raise ValueError("Source and simulation frame counts differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sim", type=Path, help="Sim render matching the trace rows; omit to draw "
                        "the trace data panel instead (never a substitute for a real render)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--trace", type=Path, help="Runner trace (multicontact_trace.npz or exec_trace.npz): "
                        "source-time mapping, physical clock and playback rate")
    parser.add_argument("--playback-fps", type=float, help="Output frame rate; defaults to the trace "
                        "playback_fps (physical clock) when a trace is given")
    parser.add_argument("--source-start-frame", type=int, default=0)
    parser.add_argument("--source-stop-frame", type=int, help="Exclusive source frame index")
    parser.add_argument("--panels", nargs=4, default=[
        "Front | physics", "Side | physics", "Robot FPV | physics", "Overhead | physics + point cloud",
    ])
    args = parser.parse_args()
    compose(args.source, args.sim, args.out, args.panels, args.fps,
            args.source_start_frame, args.source_stop_frame, args.trace, args.playback_fps)

