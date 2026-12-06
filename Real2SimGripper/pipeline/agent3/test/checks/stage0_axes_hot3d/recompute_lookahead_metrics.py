#!/usr/bin/env python3
"""Offline metric correction for the saved HOT3D lookahead candidates.

Recomputes SO(3) orientation error with SciPy rotvec magnitudes without rerunning
or changing any candidate q/base trajectory.
"""
import argparse
import csv
import json
import hashlib
import runpy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[5]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("batch_dir", nargs="?", type=Path,
                    help="candidate batch directory containing shared/after, two-station/after, and two-station-prepared/after")
args = parser.parse_args()
BASE = args.batch_dir.resolve() if args.batch_dir else ROOT / "outputs/experiments/bimanual-lookahead-20261203/hot3d"
DIRS = [BASE, BASE / "two-station", BASE / "two-station-prepared"]
RENDER = runpy.run_path(str(ROOT / "pipeline/agent3/stage0/stage0_render.py"))
_SCENE, ROBOT = RENDER["_build_scene"]()
ROBOT_JOINTS = ROBOT.get_active_joints()
ROBOT_NAMES = [joint.get_name() for joint in ROBOT_JOINTS]

def angle_rows(target, fk, valid):
    relative = np.swapaxes(target[:, :3, :3], 1, 2) @ fk[:, :3, :3]
    result = np.full(len(target), np.nan)
    ids = np.flatnonzero(valid)
    result[ids] = np.degrees(np.linalg.norm(Rotation.from_matrix(relative[ids]).as_rotvec(), axis=1))
    return result

def stats(values, mask):
    x = np.asarray(values)[np.asarray(mask, bool)]
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)),
            "max": float(np.max(x))} if len(x) else {"n": 0, "p50": None, "p95": None, "max": None}

def load_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

for folder in DIRS:
    after = folder / "after"
    npz_path = after / "candidate_poses.npz"
    if not npz_path.is_file():
        continue
    z = np.load(npz_path, allow_pickle=False)
    frames = z["frames"].astype(int)
    right_valid, left_valid = z["right_valid"].astype(bool), z["left_valid"].astype(bool)
    right_ori = angle_rows(z["right_target"], z["right_fk"], right_valid)
    left_ori = angle_rows(z["left_target"], z["left_fk"], left_valid)
    rows = load_rows(after / "metrics.csv")
    assert len(rows) == len(frames)
    commands = np.load(after / "commands.npz", allow_pickle=False)
    selected = commands["selected"].astype(int)
    selected_names = [ROBOT_NAMES[index] for index in selected]
    limits = np.vstack([ROBOT_JOINTS[index].get_limits()[0] for index in selected])
    q_selected = z["q"][:, selected]
    margins = np.minimum(q_selected - limits[:, 0], limits[:, 1] - q_selected)
    for k, row in enumerate(rows):
        row["right_orientation_error_deg"] = str(right_ori[k])
        row["left_orientation_error_deg"] = str(left_ori[k])
        nearest = int(np.argmin(margins[k]))
        bound = "lower" if q_selected[k, nearest] - limits[nearest, 0] <= limits[nearest, 1] - q_selected[k, nearest] else "upper"
        row["nearest_URDF_limit_joint"] = selected_names[nearest]
        row["nearest_URDF_limit_bound"] = bound
        row["nearest_URDF_margin_deg"] = str(float(np.degrees(margins[k, nearest])))
    with (after / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    axes = load_rows(after / "axis_frames.csv")
    assert len(axes) == len(frames)
    for k, row in enumerate(axes):
        row["right_fk_orientation_deg"] = str(right_ori[k])
        row["left_fk_orientation_deg"] = str(left_ori[k])
        row["B_right_orientation_error_deg"] = str(right_ori[k])
        row["B_left_orientation_error_deg"] = str(left_ori[k])
        nearest = int(np.argmin(margins[k]))
        row["B_nearest_URDF_joint"] = selected_names[nearest]
        row["B_nearest_URDF_bound"] = ("lower" if q_selected[k, nearest] - limits[nearest, 0] <= limits[nearest, 1] - q_selected[k, nearest] else "upper")
        row["B_nearest_URDF_margin_deg"] = str(float(np.degrees(margins[k, nearest])))
    with (after / "axis_frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(axes[0]))
        writer.writeheader(); writer.writerows(axes)

    summary_path = after / "selection.json"
    summary = json.loads(summary_path.read_text())
    summary["outputs"] = {name: name for name in ("axis_poses.npz", "candidate_poses.npz", "commands.npz", "axis_frames.csv", "metrics.csv", "pre_roll.npz", "upright_cameras.npz")}
    summary["orientation_recalculation"] = {
        "method": "degrees(norm(Rotation.from_matrix(T_target.T @ T_fk).as_rotvec()))",
        "reason": "trace/arccos rounded small nonzero SO(3) errors to exactly zero",
        "q_base_npz_unchanged": True,
        "candidate_npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
    }
    windows = summary["official_interaction_windows"]
    window_metrics = {}
    first_frame_failure = None
    for window in windows:
        wid = window["id"]
        begin, end = map(int, window["frames_inclusive"])
        mask = (frames >= begin) & (frames <= end)
        window_metrics[wid] = {}
        failures = []
        for side, ori, valid in (
            ("right", right_ori, right_valid),
            ("left", left_ori, left_valid),
        ):
            good = valid & mask
            pos_errors = np.asarray([float(rows[k][f"{side}_position_error_mm"]) for k in range(len(rows))])
            window_metrics[wid][side] = {
                "position_mm": stats(pos_errors, good), "orientation_deg": stats(ori, good)}
            for k in np.flatnonzero(good):
                if pos_errors[k] > 60. or ori[k] > 25.:
                    reason = []
                    if pos_errors[k] > 60.: reason.append("position")
                    if ori[k] > 25.: reason.append("orientation")
                    failures.append({"frame": int(frames[k]), "side": side, "reasons": reason,
                                     "position_mm": float(pos_errors[k]), "orientation_deg": float(ori[k])})
        summary.setdefault("first_window_framewise_gate_failure", {})[wid] = (
            min(failures, key=lambda x: x["frame"]) if failures else None)
        if failures:
            candidate = min(failures, key=lambda x: x["frame"])
            if first_frame_failure is None or candidate["frame"] < first_frame_failure["frame"]:
                first_frame_failure = {**candidate, "window": wid}
    summary["window_metrics"] = window_metrics
    summary["first_admission_failure_within_official_windows"] = first_frame_failure
    check_frames = sorted({int(np.flatnonzero(right_valid & left_valid)[0]), int(windows[1]["frames_inclusive"][0])})
    summary["nearest_URDF_limit"] = {
        str(frame): {
            "joint": selected_names[int(np.argmin(margins[frame]))],
            "bound": ("lower" if q_selected[frame, int(np.argmin(margins[frame]))] - limits[int(np.argmin(margins[frame])), 0] <= limits[int(np.argmin(margins[frame])), 1] - q_selected[frame, int(np.argmin(margins[frame]))] else "upper"),
            "margin_deg": float(np.degrees(np.min(margins[frame]))),
            "q_rad": float(q_selected[frame, int(np.argmin(margins[frame]))]),
            "limit_rad": [float(x) for x in limits[int(np.argmin(margins[frame]))]],
        } for frame in check_frames
    }
    if first_frame_failure is not None:
        frame = int(first_frame_failure["frame"])
        nearest = int(np.argmin(margins[frame]))
        first_frame_failure.update(nearest_URDF_joint=selected_names[nearest],
                                   nearest_URDF_bound=("lower" if q_selected[frame, nearest] - limits[nearest, 0] <= limits[nearest, 1] - q_selected[frame, nearest] else "upper"),
                                   nearest_URDF_margin_deg=float(np.degrees(margins[frame, nearest])))
    summary["full_timeline"]["right_orientation_deg"] = stats(right_ori, right_valid)
    summary["full_timeline"]["left_orientation_deg"] = stats(left_ori, left_valid)
    for window in windows:
        wid = window["id"]
        for side in ("right", "left"):
            s = window_metrics[wid][side]["orientation_deg"]
            summary["gates"]["per_window"][wid][side]["orientation_pass"] = s["p95"] <= 12. and s["max"] <= 25.
    event_rows = summary.get("event_rows", {})
    for frame_s, data in event_rows.items():
        k = int(frame_s)
        if right_valid[k]: data["right"]["orientation_deg"] = float(right_ori[k])
        if left_valid[k]: data["left"]["orientation_deg"] = float(left_ori[k])
    key_rows = {}
    first_both = int(np.flatnonzero(right_valid & left_valid)[0])
    for frame in sorted({first_both, int(windows[1]["frames_inclusive"][0])}):
        key_rows[str(frame)] = {
            "right": {"position_mm": float(rows[frame]["right_position_error_mm"]),
                      "orientation_deg": float(right_ori[frame])},
            "left": {"position_mm": float(rows[frame]["left_position_error_mm"]),
                     "orientation_deg": float(left_ori[frame])},
        }
    summary["first_dual_valid_and_second_window_start"] = key_rows
    if summary.get("prepare_first_valid"):
        summary["first_dual_valid_pose"].pop("single_pose_wbc", None)
        summary["first_dual_valid_pose"]["forward_replay_errors"] = {
            side: key_rows[str(first_both)][side] for side in ("right", "left")
        }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

prepared = BASE / "two-station-prepared/after"
unprepared = BASE / "two-station/after"
if (prepared / "selection.json").is_file() and (unprepared / "selection.json").is_file():
    ps, us = json.loads((prepared / "selection.json").read_text()), json.loads((unprepared / "selection.json").read_text())
    pm, um = load_rows(prepared / "metrics.csv"), load_rows(unprepared / "metrics.csv")
    pframes = {int(row["source_frame"]): row for row in pm}
    uframes = {int(row["source_frame"]): row for row in um}
    effect = {}
    first_both = int(ps["first_dual_valid_frame"])
    second_begin = int(ps["official_interaction_windows"][1]["frames_inclusive"][0])
    for frame in sorted({first_both, second_begin}):
        p, u = pframes[frame], uframes[frame]
        effect[str(frame)] = {"unprepared": {}, "prepared": {}, "delta_prepared_minus_unprepared": {}}
        for side in ("right", "left"):
            position_key = f"{side}_position_error_mm"
            orientation_key = f"{side}_orientation_error_deg"
            effect[str(frame)]["unprepared"][side] = {
                "position_error_mm": float(u[position_key]), "orientation_error_deg": float(u[orientation_key])}
            effect[str(frame)]["prepared"][side] = {
                "position_mm": float(p[position_key]), "orientation_deg": float(p[orientation_key])}
            effect[str(frame)]["delta_prepared_minus_unprepared"][side] = {
                "position_mm": float(p[position_key]) - float(u[position_key]),
                "orientation_deg": float(p[orientation_key]) - float(u[orientation_key])}
    ps["preposition_effect_vs_unprepared_two_station"] = effect
    (prepared / "selection.json").write_text(json.dumps(ps, indent=2) + "\n")
print("SO(3) orientation metrics corrected for existing candidate outputs; q/base arrays unchanged.")
