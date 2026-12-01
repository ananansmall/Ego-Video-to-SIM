#!/usr/bin/env python3
"""Render Stage 0 pad centers against optimized command targets."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
EXAMPLES = ROOT / "examples/r1_multicontact"
TRACKS = ROOT / "examples/r1_multicontact/runs/shared-time-20261117/trajectory_overlay"
sys.path.insert(0, str(EXAMPLES))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACKS))
from replay_multicontact import _build_scene, rg, resolved_supports
from render_tracks import marker, trail, caption, writer
from render_source_and_sim import compose

RED = (40, 45, 245)
BLACK = (20, 20, 20)
WHITE = (248, 248, 248)
AA = cv2.LINE_AA
OUT = Path(__file__).resolve().parent

CASES = {
    "456": {
        "title": "456 headset box",
        "stage0": "examples/456483158-mobile-grasp/runs/stage0-consolidation-v1/stage0/stage0_trace.npz",
        "stage_key": "T_world_pad",
        "stage_frames": "src_frames",
        "stage_mask": "hand_observed",
        "run": "examples/r1_multicontact/runs/progressive-body-20261117/headset-protected/multicontact_trace.npz",
        "command_key": "commanded_pad",
        "package": "examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2",
        "source": "examples/456483158.mp4",
        "panels": ("Front | Stage 0 / optimized", "Side | Stage 0 / optimized", "Robot FPV", "Overhead | Stage 0 / optimized"),
        "registered": True,
    },
    "chairbottle": {
        "title": "Chairbottle wood to white chair",
        "stage0": "examples/retarget-checks/chairbottle/chairbottle_exec_trace.npz",
        "stage_key": "pad_target",
        "stage_frames": "frame",
        "stage_mask_file": "/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/chairbottle/ef3r_right_targets.npz",
        "stage_mask": "valid",
        "run": "examples/r1_multicontact/runs/contact-policy-20261117/chairbottle/wood-white-376/replay-tracking-margin/multicontact_trace.npz",
        "command_key": "commanded_pad",
        "package": "examples/r1_multicontact/runs/contact-policy-20261117/chairbottle/wood-white-376/package-verified-tracking-margin",
        "source": "/cto_studio/linzhengan/mano_ws/HaWoR/example/chairbottle.mp4",
        "panels": ("Front | optimized R1", "Side | optimized R1", "Stage 0 | native XY/XZ", "Overhead | optimized R1"),
        "registered": False,
    },
    "ep4": {
        "title": "EgoExplorer ep4 small flask",
        "stage0": "examples/egoexplore/ep4/runs/source-small-flask-20261117/tracking/source_right_wrist_ras_metric.npz",
        "stage_key": "T_world_pad_retarget",
        "stage_frames": "source_frames",
        "stage_mask": "valid_not_filled",
        "run": "examples/r1_multicontact/runs/contact-policy-20261117/ep4/physics-preserve-rigid/multicontact_trace.npz",
        "command_key": "commanded_pad",
        "package": "examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package",
        "source": "/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4",
        "panels": ("Front | Stage 0 / optimized", "Side | Stage 0 / optimized", "Robot FPV", "Overhead | Stage 0 / optimized"),
        "registered": True,
    },
}


def positions(array):
    a = np.asarray(array, dtype=float)
    return a[:, :3, 3] if a.ndim == 3 and a.shape[1:] == (4, 4) else a


def load_case(name):
    cfg = CASES[name]
    with np.load(ROOT / cfg["stage0"], allow_pickle=False) as stage:
        stage_frames = np.asarray(stage[cfg["stage_frames"]], dtype=float)
        stage_points = positions(stage[cfg["stage_key"]])
        if cfg["stage_mask"] == "valid_not_filled":
            stage_mask = np.asarray(stage["valid"], bool) & ~np.asarray(stage["filled"], bool)
        elif cfg.get("stage_mask_file"):
            with np.load(cfg["stage_mask_file"], allow_pickle=False) as mask_source:
                stage_mask = np.asarray(mask_source[cfg["stage_mask"]], bool)
        else:
            stage_mask = np.asarray(stage[cfg["stage_mask"]], bool)
    with np.load(ROOT / cfg["run"], allow_pickle=False) as run:
        run_frames = np.asarray(run["source_time_frames"], dtype=float)
        command_points = positions(run[cfg["command_key"]])
        source_frames = np.asarray(run["source_frames"], dtype=int)
        source_fps = float(run["source_fps"])
        playback_fps = float(run["playback_fps"])
    if not (len(stage_frames) == len(stage_points) == len(stage_mask)):
        raise ValueError(f"{name}: Stage 0 frame, position, and mask lengths differ")
    if not (len(run_frames) == len(command_points) == len(source_frames)):
        raise ValueError(f"{name}: command and playback timeline lengths differ")
    if np.any(np.diff(stage_frames) <= 0) or np.any(np.diff(run_frames) <= 0):
        raise ValueError(f"{name}: source frame timelines must be strictly increasing")
    if not np.isfinite(command_points).all():
        raise ValueError(f"{name}: optimized pad command contains non-finite points")
    window = (stage_frames >= run_frames[0]) & (stage_frames <= run_frames[-1])
    stage_mask &= window & np.isfinite(stage_points).all(axis=1)
    stage_line = stage_points.copy()
    stage_line[~stage_mask] = np.nan
    gaps = np.diff(stage_frames) != 1
    stage_line[1:][gaps] = np.nan
    return cfg, stage_frames, stage_points, stage_line, stage_mask, run_frames, command_points, source_frames, source_fps, playback_fps


def camera_calibration(package):
    package = Path(package)
    metadata = json.loads((package / "geometry.json").read_text())
    supports = resolved_supports(package, metadata["supports"])
    centers = np.asarray([item["center"] for item in supports.values()], dtype=float)
    middle = centers.mean(axis=0)
    middle[2] += float(metadata.get("render_target_height_m", .5))
    framing = max(1., float(np.linalg.norm(centers[:, :2] - middle[:2], axis=1).max() / .7))
    scene, _ = _build_scene(planar_base=True)
    specs = (("front", 51, [-1.55, -1.35, .95], 0, 0),
             ("side", 51, [1.68, -.39, .85], 480, 0),
             ("overhead", 54, [.03, -.10, 2.10], 480, 360))
    result = []
    for name, fov, offset, u, v in specs:
        cam = scene.add_camera(name, 480, 360, np.deg2rad(fov), .025, 30.)
        cam.entity.set_pose(rg.look_at_pose(middle + framing * np.asarray(offset), middle))
        result.append((np.asarray(cam.get_intrinsic_matrix()), np.asarray(cam.get_extrinsic_matrix()), u, v))
    return result


def project(points, calibration):
    k, ext, _, _ = calibration
    xyz = points @ ext[:3, :3].T + ext[:3, 3]
    homogeneous = xyz @ k.T
    pixels = homogeneous[:, :2] / homogeneous[:, 2, None]
    valid = np.isfinite(pixels).all(axis=1) & (xyz[:, 2] > .025)
    pixels[~valid] = np.nan
    return pixels


def native_stage_panel(points, valid, frames, current_frame):
    canvas = np.full((360, 480, 3), 246, np.uint8)
    axes = ((0, 1, "X", "Y"), (0, 2, "X", "Z"))
    for panel_row, (x_axis, y_axis, x_label, y_label) in enumerate(axes):
        y0 = 39 + panel_row * 158
        x0, x1 = 57, 458
        y1 = y0 + 116
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 255, 255), -1)
        for frac in (.0, .5, 1.0):
            gx = int(x0 + frac * (x1 - x0))
            gy = int(y0 + frac * (y1 - y0))
            cv2.line(canvas, (gx, y0), (gx, y1), (224, 226, 229), 1, AA)
            cv2.line(canvas, (x0, gy), (x1, gy), (224, 226, 229), 1, AA)
        data = points[valid]
        if not len(data):
            continue
        xlo, xhi = float(data[:, x_axis].min()), float(data[:, x_axis].max())
        ylo, yhi = float(data[:, y_axis].min()), float(data[:, y_axis].max())
        padx, pady = max((xhi - xlo) * .08, .02), max((yhi - ylo) * .08, .02)
        xlo, xhi, ylo, yhi = xlo - padx, xhi + padx, ylo - pady, yhi + pady
        cv2.putText(canvas, f"{x_label} ({xlo:.2f}..{xhi:.2f} m)", (x0, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, .36, BLACK, 1, AA)
        cv2.putText(canvas, f"{y_label} ({ylo:.2f}..{yhi:.2f} m)", (x0 + 214, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, .36, BLACK, 1, AA)
        upto = valid & (frames <= current_frame)
        hist = points[upto]
        if not len(hist):
            continue
        xy = np.column_stack((x0 + (hist[:, x_axis] - xlo) / (xhi - xlo) * (x1 - x0),
                              y1 - (hist[:, y_axis] - ylo) / (yhi - ylo) * (y1 - y0)))
        cv2.polylines(canvas, [np.rint(xy).astype(np.int32)], False, BLACK, 3, AA)
        cv2.circle(canvas, tuple(np.rint(xy[-1]).astype(int)), 5, BLACK, -1, AA)
    return canvas


def render_case(name):
    cfg, stage_frames, stage_points, stage_line, stage_mask, run_frames, command_points, source_frames, source_fps, playback_fps = load_case(name)
    cameras = camera_calibration(ROOT / cfg["package"])
    stage_draw = stage_line.copy()
    stage_draw[~stage_mask] = np.nan
    stage_pixels = [project(stage_draw, cam) for cam in cameras] if cfg["registered"] else None
    stage_marker_points = stage_points.copy()
    stage_marker_points[~stage_mask] = np.nan
    marker_pixels = [project(stage_marker_points, cam) for cam in cameras] if cfg["registered"] else None
    command_pixels = [project(command_points, cam) for cam in cameras]
    source = ROOT / cfg["source"] if not Path(cfg["source"]).is_absolute() else Path(cfg["source"])
    run_path = ROOT / cfg["run"]
    output = OUT / f"{name}_stage0_vs_optimized.mp4"
    with TemporaryDirectory(dir=OUT, prefix=f".{name}-") as temp:
        sim_out = Path(temp) / "four_views_tracks.mp4"
        with imageio.get_reader(run_path.parent / "four_views.mp4") as reader, writer(sim_out, playback_fps) as video:
            count = 0
            visible = {"stage0_front": 0, "stage0_side": 0, "stage0_overhead": 0,
                       "command_front": 0, "command_side": 0, "command_overhead": 0}
            for i, raw in enumerate(reader):
                if i >= len(run_frames):
                    raise ValueError(f"{name}: rendered more simulation frames than command rows")
                canvas = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
                frame = run_frames[i]
                stop = int(np.searchsorted(stage_frames, frame + 1e-6, side="right"))
                if cfg["registered"]:
                    for view_index, cal in enumerate(cameras):
                        _, _, u, v = cal
                        view = canvas[v:v + 360, u:u + 480].copy()
                        trail(view, stage_pixels[view_index][:stop], BLACK, 3, dashed=True)
                        trail(view, command_pixels[view_index][:i + 1], RED, 4)
                        exact = np.flatnonzero(np.isclose(stage_frames, frame, atol=.01) & stage_mask)
                        if len(exact):
                            marker(view, marker_pixels[view_index][int(exact[-1])], BLACK, 7)
                        marker(view, command_pixels[view_index][i], RED, 8)
                        canvas[v:v + 360, u:u + 480] = view
                        key = ("front", "side", "overhead")[view_index]
                        visible[f"command_{key}"] += int(np.isfinite(command_pixels[view_index][i]).all())
                        if len(exact):
                            visible[f"stage0_{key}"] += int(np.isfinite(marker_pixels[view_index][int(exact[-1])]).all())
                    ribbon = canvas[323:360, :]
                    cv2.rectangle(ribbon, (0, 0), (959, 36), (25, 25, 25), -1)
                    for x, label, ink in ((12, "STAGE 0 PAD CENTER", BLACK), (360, "OPTIMIZED COMMAND PAD CENTER", RED)):
                        cv2.line(ribbon, (x, 18), (x + 24, 18), WHITE, 8, AA)
                        cv2.line(ribbon, (x, 18), (x + 24, 18), ink, 5, AA)
                        caption(ribbon, label, (x + 31, 23), .48)
                else:
                    # Registration is unverified, so keep the native Stage 0 path out of R1 camera coordinates.
                    canvas[360:720, 0:480] = cv2.cvtColor(native_stage_panel(stage_points, stage_mask, stage_frames, frame), cv2.COLOR_RGB2BGR)
                    for view_index, cal in enumerate(cameras):
                        _, _, u, v = cal
                        view = canvas[v:v + 360, u:u + 480].copy()
                        trail(view, command_pixels[view_index][:i + 1], RED, 4)
                        marker(view, command_pixels[view_index][i], RED, 8)
                        canvas[v:v + 360, u:u + 480] = view
                        key = ("front", "side", "overhead")[view_index]
                        visible[f"command_{key}"] += int(np.isfinite(command_pixels[view_index][i]).all())
                    ribbon = canvas[323:360, :]
                    cv2.rectangle(ribbon, (0, 0), (959, 36), (25, 25, 25), -1)
                    caption(ribbon, "BLACK: Stage 0 native frame   |   RED: optimized R1 command | source registration unverified", (12, 24), .48)
                video.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                count += 1
            if count != len(run_frames):
                raise ValueError(f"{name}: sim video has {count} frames for {len(run_frames)} command rows")
        compose(source, sim_out, output, cfg["panels"], source_fps,
                int(source_frames[0]), int(source_frames[-1]) + 1,
                trace=run_path, playback_fps=playback_fps)
    exact = np.flatnonzero(np.isin(stage_frames, run_frames) & stage_mask)
    exact_frames = stage_frames[exact].astype(int)
    lookup = {int(f): i for i, f in enumerate(run_frames)}
    errors_mm = []
    if cfg["registered"]:
        for frame, index in zip(exact_frames, exact):
            if int(frame) in lookup:
                errors_mm.append(float(np.linalg.norm(stage_points[index] - command_points[lookup[int(frame)]]) * 1000))
    qa = {
        "case": name,
        "source_range": [int(source_frames[0]), int(source_frames[-1])],
        "frames": count,
        "fps": playback_fps,
        "stage0_input": cfg["stage0"],
        "stage0_key": cfg["stage_key"],
        "stage0_mask": cfg["stage_mask"],
        "stage0_valid_rows_in_window": int(stage_mask.sum()),
        "stage0_exact_source_frame_matches": int(len(errors_mm) if cfg["registered"] else len(exact_frames)),
        "optimized_input": cfg["run"],
        "optimized_key": cfg["command_key"],
        "camera_mode": "shared R1 project cameras" if cfg["registered"] else "separate native Stage 0 panel and R1 project cameras; no cross-frame alignment",
        "visible_center_markers": visible,
        "position_error_p95_mm_on_exact_observed_frames": float(np.percentile(errors_mm, 95)) if errors_mm else None,
        "color_bgr": {"stage0": list(BLACK), "optimized": list(RED)},
        "output": str(output),
    }
    (OUT / f"{name}_qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    print(json.dumps(qa, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "all"), default="all")
    args = parser.parse_args()
    names = list(CASES) if args.case == "all" else [args.case]
    for name in names:
        render_case(name)


if __name__ == "__main__":
    main()
