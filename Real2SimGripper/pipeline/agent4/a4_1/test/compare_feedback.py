"""Compare one registered pair under two carry controllers; consumes existing physics audits."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

from compare_placement import inspect_rest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from placement_variant import ROOT, digest

sys.path.insert(0, str(ROOT / "pipeline/agent3/stage2"))
from contact_replay_policy import locked_xy_drift_mm


def read_run(folder, pair, pair_sha, geom, center, rest_span_mm):
    verdict = json.loads((folder / "verdict.json").read_text())
    audit = json.loads((folder / "contact_replay_audit.json").read_text())
    with np.load(folder / "multicontact_trace.npz", allow_pickle=False) as trace:
        if pair_sha != str(trace["loaded_pair_sha256"]) or pair_sha != verdict["loaded_pair_sha256"]:
            raise ValueError("Execution identity differs from supplied pair")
        locked = trace["transport_lock_rows"]
        base_drift = locked_xy_drift_mm(trace["base_se2"], locked)
        rests = inspect_rest(verdict, trace, pair, geom, center, rest_span_mm)
        carry = audit["carry"]
        entering_seat = (trace["placement_active_rows"] & trace["carry_lower_started_rows"]
                         & trace["transport_lock_rows"])
        entries = np.flatnonzero(entering_seat & ~np.r_[False, entering_seat[:-1]])
        entry = next((i for i in entries if i > 0), None)
        seat_step = None
        if entry is not None:
            seat_step = {"source_frame": int(trace["source_frames"][entry])}
            for key in ("right_task_pad", "command_pad_fk", "actual_pad", "actual_object"):
                xy = trace[key][entry-1:entry+1, :2, 3]
                seat_step[key + "_xy_step_mm"] = float(1000. * np.linalg.norm(xy[1] - xy[0]))
        return dict(
            trace_sha256=digest(folder / "multicontact_trace.npz"), rows=len(locked),
            feedback=verdict.get("carry_slip_feedback_enabled"),
            continuous_seat_ik=verdict.get("continuous_seat_ik_enabled", False),
            fixed_base=verdict["fixed_base"],
            release_station_xy_m=verdict.get("release_station_xy_offset_m") or [0., 0.],
            release_station_screen_applied=bool(verdict.get("release_station_trials")),
            gaze=verdict.get("ik_object_gaze_phase") or ("whole" if verdict.get("ik_object_gaze_enabled") else "off"),
            transport_confirmed_rows=verdict["hard_gates"]["transport_confirmed_rows"],
            torso_angle_max_deg=verdict["hard_gates"]["torso_pitch_actual_max_deg"],
            loaded_seat_entry=seat_step,
            lift_confirmed=verdict["hard_gates"]["lift_confirmed"],
            max_locked_base_xy_drift_mm=float(np.max(base_drift[locked])) if locked.any() else None,
            blocked_plan_motion_rows=int(trace["premature_transport_rows"].sum()),
            permitted_carry_rows=int(trace["carry_permitted_rows"].sum()),
            carry_slip_max_mm=max((c["slip_max_mm"] for c in carry), default=None),
            carry_slip_max_deg=max((c["slip_max_deg"] for c in carry), default=None),
            open_frames=verdict["measured_open_source_frames"],
            authorization_frames=verdict["release_authorization_source_frames"],
            validated_rest=rests,
            joint_limits_ok=verdict["hard_gates"].get("joint_limits_ok"),
            torso_reference_met=verdict["hard_gates"].get("torso_pitch_within_hard_limits"),
            collisions_robot_support_frames=verdict["hard_gates"].get("robot_support_collision_frames"),
            collisions_self_gate_frames=verdict["hard_gates"].get("self_collision_gate_frames"),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "original", "feedback"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/mobile/mobile_physics_gates.json")
    ap.add_argument("--station-view", action="store_true",
                    help="Compare one change in fixed station or gaze phase with carry and seat controllers frozen")
    args = ap.parse_args()
    pair_path = args.package / "paired_targets.npz"
    sha = digest(pair_path)
    geom = json.loads((args.package / "geometry.json").read_text())
    config = json.loads(args.config.read_text())
    with np.load(pair_path, allow_pickle=False) as pair:
        obj = geom["objects"][str(pair["object_ids"][0])]
        mesh = args.package / obj.get("collision_mesh", obj["mesh"])
        center = trimesh.load(mesh, force="mesh", process=False).centroid
        settings = (pair, sha, geom, center, config["verification"].get("rest_position_span_mm", 5.))
        a = read_run(args.original, *settings)
        b = read_run(args.feedback, *settings)
    if args.station_view:
        if any(a[key] != b[key] for key in ("feedback", "continuous_seat_ik")):
            raise ValueError("Carry feedback and seating IK must match")
        if sum(a[key] != b[key] for key in ("fixed_base", "gaze", "release_station_screen_applied", "release_station_xy_m")) != 1:
            raise ValueError("Expected exactly one change in station or visibility policy")
        print(json.dumps(dict(pair_sha256=sha, analysis_config_sha256=digest(args.config),
                              control=a, candidate=b), indent=2, allow_nan=False))
        return
    if b["feedback"] is not True:
        raise ValueError("Second replay must have carry feedback enabled")
    if a["feedback"] is True:
        if a["continuous_seat_ik"] or not b["continuous_seat_ik"]:
            raise ValueError("Two feedback runs must compare standard against continuous loaded descent")
    elif a["continuous_seat_ik"] != b["continuous_seat_ik"]:
        raise ValueError("Both controller options changed in this comparison")
    print(json.dumps(dict(pair_sha256=sha, analysis_config_sha256=digest(args.config),
                          control=a, feedback=b), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
