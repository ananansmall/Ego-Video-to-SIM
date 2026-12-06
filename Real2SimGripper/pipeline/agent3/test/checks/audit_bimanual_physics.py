#!/usr/bin/env python3
"""Read a bilateral Stage 2 trace and report per-row pose and contact evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def pose_error(target, actual, valid):
    error = np.full((len(target), 2), np.nan)
    a, b = target[valid], actual[valid]
    error[valid, 0] = 1_000 * np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1)
    error[valid, 1] = np.rad2deg(Rotation.from_matrix(
        a[:, :3, :3].transpose(0, 2, 1) @ b[:, :3, :3]).magnitude())
    return error


def audit(pair, trace, output):
    with np.load(pair, allow_pickle=False) as p, np.load(trace, allow_pickle=False) as t:
        if str(t["loaded_pair_sha256"].item()) != hashlib.sha256(pair.read_bytes()).hexdigest():
            raise ValueError("Physics trace was produced with another pair")
        source_clock = p["src_frames"]
        frame = t["source_frames"]
        in_source = ~t["terminal_hold_rows"]
        right = in_source & np.isfinite(t["source_pad"]).all(axis=(1, 2))
        left = in_source & t["left_pad_valid"]
        fields = (
            ("right_source_to_task", t["source_pad"], t["right_task_pad"], right),
            ("right_task_to_issued_fk", t["right_task_pad"], t["command_pad_fk"], right),
            ("right_issued_fk_to_measured", t["command_pad_fk"], t["actual_pad"], right),
            ("right_source_to_measured", t["source_pad"], t["actual_pad"], right),
            ("left_source_to_measured", t["source_pad_left"], t["actual_pad_left"], left),
        )
        signal_keys = ("bilateral_substeps", "bilateral_substeps_left", "authorized_release",
                       "measured_opening", "withdrawal_clear", "support_only_substeps",
                       "object_clearance_mm", "support_collision_substeps", "self_collision_substeps",
                       "transport_confirmed_rows", "guarded_rest_rows", "guarded_rejoin_rows")
        inactive = np.zeros(len(frame), dtype=bool)
        released_row = t.get("release_source_rows", np.full(len(frame), -1, dtype=int))
        released_reached = t.get("release_source_reached", inactive)
        retraced = released_row >= 0
        if np.any(released_row[retraced] >= len(source_clock)) or np.any(released_reached & ~retraced):
            raise ValueError("Invalid release reference in trace")
        original = p["original_source_frame"] if "original_source_frame" in p else source_clock
        original_frame = np.interp(t["source_time_frames"], source_clock, original)
        errors = {name: pose_error(target, actual, valid) for name, target, actual, valid in fields}
        phase = np.select(
            [retraced, t["guarded_rejoin_rows"], t["guarded_rest_rows"], t.get("measured_seat_rows", inactive),
             t.get("carry_lower_started_rows", inactive), t.get("carry_plan_replanned_rows", inactive)],
            ["ordered_source_return", "endpoint_return", "safe_release_and_rest", "measured_seating",
             "approach_support", "carry_plan"], default="source_tracking")
        retraced_goal = p["T_world_pad"][np.maximum(0, released_row)]
        retraced_error = pose_error(retraced_goal, t["actual_pad"], retraced)
        release_lift = t.get("release_source_support_lift_m", np.zeros(len(frame)))
        retraced_goal[:, 2, 3] += release_lift
        release_goal_error = pose_error(retraced_goal, t["actual_pad"], retraced)
        raw_error = pose_error(t["source_pad"], t["right_task_pad"], np.ones(len(frame), dtype=bool))
        columns = dict(control_frame=frame, original_source_frame=original_frame,
                       right_target_phase=phase, release_reference_pair_row=released_row,
                       release_reference_original_frame=np.where(retraced, original[released_row], np.nan),
                       release_reference_reached=released_reached,
                       release_reference_to_measured_mm=retraced_error[:, 0],
                       release_reference_to_measured_deg=retraced_error[:, 1],
                       release_support_lift_mm=release_lift * 1000.,
                       release_clearance_goal_to_measured_mm=release_goal_error[:, 0],
                       raw_same_row_source_to_task_mm=raw_error[:, 0],
                       sim_time_s=t["sim_time_s"], terminal_hold=t["terminal_hold_rows"],
                       left_target_valid=left, **{key: t[key] for key in signal_keys})
        for name, error in errors.items():
            columns[f"{name}_mm"], columns[f"{name}_deg"] = error.T
        for name, key in (("right_source_step", "source_pad"), ("right_task_step", "right_task_pad"),
                          ("right_issued_step", "command_pad_fk"), ("right_measured_step", "actual_pad")):
            poses = t[key]
            valid = np.isfinite(poses).all(axis=(1, 2))
            step = pose_error(poses[:-1], poses[1:], valid[:-1] & valid[1:])
            columns[f"{name}_mm"], columns[f"{name}_deg"] = np.vstack((np.full((1, 2), np.nan), step)).T
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.with_suffix(".csv").open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(zip(*columns.values()))
        summary = {name: {
            "rows": int(np.isfinite(error[:, 0]).sum()),
            "p95_mm_deg": np.nanpercentile(error, 95, axis=0).tolist(),
            "max_mm_deg": np.nanmax(error, axis=0).tolist(),
        } for name, error in errors.items()}
        summary["pair_sha256"] = str(t["loaded_pair_sha256"].item())
        summary["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
        summary["right_final_source_to_measured_mm_deg"] = pose_error(
            p["T_world_pad"][-1:], t["actual_pad"][-1:], np.ones(1, dtype=bool))[0].tolist()
        summary["right_source_task_phase_summary"] = {
            name: dict(rows=int(mask.sum()), first_row=int(np.flatnonzero(mask)[0]),
                       last_row=int(np.flatnonzero(mask)[-1]),
                       source_to_task_mm_p95=float(np.percentile(raw_error[mask, 0], 95)))
            for name in np.unique(phase) if (mask := (phase == name) & in_source).any()
        }
        if retraced.any():
            summary["ordered_release_source"] = dict(
                first_pair_row=int(released_row[retraced][0]),
                final_pair_row=int(released_row[retraced][-1]),
                requested_waypoints=len(np.unique(released_row[retraced])),
                reached_waypoints=len(np.unique(released_row[retraced & released_reached])),
                support_lift_max_mm=float(release_lift.max() * 1000.),
                measured_clearance_goal_p95_mm_deg=(
                    np.percentile(release_goal_error[released_reached], 95, axis=0).tolist()
                    if released_reached.any() else None),
                measured_reached_p95_mm_deg=(np.percentile(retraced_error[released_reached], 95, axis=0).tolist()
                                              if released_reached.any() else None))
        summary["execution_rows"] = len(frame)
        summary["source_rows"] = int(in_source.sum())
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.pair, args.trace, args.output)
