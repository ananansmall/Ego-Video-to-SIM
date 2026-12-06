"""Summarize actual base movement and produce a GIF from the public renderer."""
import argparse
import json
from pathlib import Path

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw


def summarize(package, run):
    with np.load(package / "paired_targets.npz") as pair, np.load(
            run / "multicontact_trace.npz") as trace:
        rows = np.clip(np.searchsorted(pair["src_frames"], trace["source_time_frames"],
                                       side="right") - 1, 0, len(pair["phase"]) - 1)
        phases = pair["phase"][rows]
        route = pair["base_reference_se2"]
        base, q = trace["base_world_se2"], trace["q_actual"]
        base_target = trace["base_world_se2_target"]
        reference_cup = pair["T_world_object"][-1]
        sim_time = trace["sim_time_s"]
        with np.load(package / "execution_seed.npz") as seed:
            names = list(seed["active_joint_names"])
        parked = [names.index(f"left_arm_joint{i}") for i in range(1, 7)]
        right = [names.index(f"right_arm_joint{i}") for i in range(1, 7)]
        turn = np.rad2deg(np.unwrap(base[:, 2]) - base[0, 2])
        path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1))]
        authorization = np.flatnonzero(trace["authorized_release"])
        opening = np.flatnonzero(trace["measured_opening"])
        bilateral = np.flatnonzero(trace["bilateral_substeps"])
        cup = trace["actual_object"]
        wrist = trace["actual_pad"]
    verdict = json.loads((run / "verdict.json").read_text())
    geometry = json.loads((package / "geometry.json").read_text())
    support_xy = np.asarray([s["center"] for s in geometry["supports"].values()])
    expected_yaw = float(np.rad2deg(np.unwrap(route[:, 2])[-1]-route[0, 2]))
    endpoint_error_mm = float(1000*np.linalg.norm(base[-1, :2]-route[-1, :2]))
    gates = verdict["hard_gates"]
    checks = {
        "qualified_lift": gates["lift_confirmed"],
        "base_arrival": endpoint_error_mm <= 20. and abs(turn[-1]-expected_yaw) <= 5.,
        "no_premature_motion": gates["premature_transport_rows"] == 0,
        "release_and_rest": len(authorization) > 0 and len(opening) > 0
                            and authorization[0] < opening[0] and gates["settle_rest_verified"] >= 1,
        "no_self_or_support_collision": gates["self_collision_gate_frames"] == 0
                                         and gates["robot_support_collision_frames"] == 0,
    }
    values = {
        "table_spacing_m": float(np.linalg.norm(support_xy[1,:2]-support_xy[0,:2])),
        "rear_minus_front_table_height_mm": float(1000*(support_xy[1,2]-support_xy[0,2])),
        "planned_base_displacement_m": float(np.linalg.norm(route[-1,:2]-route[0,:2])),
        "planned_yaw_change_deg": expected_yaw,
        "base_endpoint_error_mm": endpoint_error_mm,
        "base_tracking_p95_mm": float(1000*np.percentile(
            np.linalg.norm(base[:, :2]-base_target[:, :2], axis=1), 95)),
        "final_cup_xy_error_mm": float(1000*np.linalg.norm(cup[-1,:2,3]-reference_cup[:2,3])),
        "regression_checks": {name: bool(passed) for name, passed in checks.items()},
        "physical_regression_pass": bool(all(checks.values())),
        "rows": len(base),
        "final_yaw_change_deg": float(turn[-1]),
        "actual_base_path_m": float(path[-1]),
        "actual_base_displacement_m": float(np.linalg.norm(base[-1, :2]-base[0, :2])),
        "base_xy_first_half_s_drift_mm": float(1000*np.max(
            np.linalg.norm(base[sim_time <= sim_time[0]+.5, :2]-base[0, :2], axis=1))),
        "max_idle_left_joint_change_deg": float(np.rad2deg(np.max(
            np.abs(q[:, parked]-q[:1, parked])))),
        "right_arm_first_half_s_joint_change_deg": float(np.rad2deg(np.max(
            np.abs(q[sim_time <= sim_time[0]+.5][:, right]-q[:1, right])))),
        "right_arm_peak_adjacent_joint_step_deg": float(np.rad2deg(np.max(
            np.abs(np.diff(q[:, right], axis=0))))),
        "right_elbow_joint3_abs_deg_at_first_bilateral": (
            float(abs(np.rad2deg(q[bilateral[0], right[2]]))) if len(bilateral) else None),
        "cup_lift_mm": float(1000*np.max(cup[:, 2, 3]-cup[0, 2, 3])),
        "final_pad_to_cup_mm": float(1000*np.linalg.norm(wrist[-1, :3, 3]-cup[-1, :3, 3])),
        "first_authorized_row": int(authorization[0]) if len(authorization) else None,
        "first_measured_open_row": int(opening[0]) if len(opening) else None,
        "gates": verdict["hard_gates"],
    }
    (run / "motion_summary.json").write_text(json.dumps(values, indent=2) + "\n")
    return phases, sim_time, path, turn


def gif(package, run):
    phases, times, distance, turn = summarize(package, run)
    frames = []
    durations = []
    with iio.get_reader(run / "four_views.mp4") as overview:
        for row in range(0, len(times), 5):
            views = Image.fromarray(overview.get_data(row))
            width, height = views.size
            main = views.crop((0, 0, width//2, height//2)).resize((448, 336))
            overhead = views.crop((width//2, height//2, width, height)).resize((336, 252))
            image = Image.new("RGB", (784, 370), "#161b22")
            image.paste(main, (0, 34))
            image.paste(overhead, (448, 60))
            draw = ImageDraw.Draw(image)
            phase = phases[row].upper()
            if phase == "TURN" and abs(turn[row]) >= 175 and distance[row] > .01:
                phase = "CARRY FORWARD"
            draw.text((10, 10),
                      f"{phase} | {times[row]:.1f}s | BASE {distance[row]:.2f}m | TURN {turn[row]:.1f} deg",
                      fill="white")
            draw.text((460, 40), "TOP DOWN", fill="white")
            frames.append(image)
            end = min(row+5, len(times)-1)
            durations.append(max(80, round(450*(times[end]-times[row]))))
    frames[0].save(run / "overview_and_overhead.gif", save_all=True,
                   append_images=frames[1:], duration=durations, loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    if args.metrics_only:
        summarize(args.package, args.run)
    else:
        gif(args.package, args.run)
