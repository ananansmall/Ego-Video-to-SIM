#!/usr/bin/env python3
"""Compare origin and XY release-station replays on the same source pair."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def physics_dir(run):
    return run / "physics" if (run / "physics/multicontact_trace.npz").is_file() else run


def first_incomplete_stage(run, physics, verdict):
    stages = [
        ("physics replay", physics / "multicontact_trace.npz"),
        ("contact audit", physics / "contact_replay_audit.json"),
        ("render", physics / "source_and_sim.mp4"),
        ("head visibility", run / "head_visibility.csv"),
        ("episode packaging", run / "episode/episode.hdf5"),
        ("independent readback", run / "readback.json"),
        ("mount verification", run / "mounts.json"),
        ("task-view coverage", run / "coverage.json"),
    ]
    for name, path in stages:
        if not path.is_file():
            return name
    if not verdict:
        return "physics verdict"
    return None


def compare(origin, candidate, package, output):
    origin_physics, candidate_physics = physics_dir(origin), physics_dir(candidate)
    pair_path = package / "paired_targets.npz"
    pair_sha = sha256(pair_path)
    origin_trace_path = origin_physics / "multicontact_trace.npz"
    candidate_trace_path = candidate_physics / "multicontact_trace.npz"
    if not origin_trace_path.is_file():
        raise FileNotFoundError(origin_trace_path)
    with np.load(origin_trace_path, allow_pickle=True) as source:
        origin_trace = {k: source[k] for k in ("loaded_pair_sha256", "source_frames", "base_world_se2",
                                                "base_world_se2_target", "base_settled", "authorized_release")}
    candidate_verdict_path = candidate_physics / "verdict.json"
    candidate_verdict = json.loads(candidate_verdict_path.read_text()) if candidate_verdict_path.is_file() else {}
    report = {
        "method": "same-pair physical XY replay against origin control",
        "source_pair_sha256": pair_sha,
        "origin_trace_sha256": sha256(origin_trace_path),
        "candidate_trace_sha256": sha256(candidate_trace_path) if candidate_trace_path.is_file() else None,
        "origin_run": str(origin),
        "candidate_run": str(candidate),
        "first_incomplete_stage": first_incomplete_stage(candidate, candidate_physics, candidate_verdict),
    }
    if str(origin_trace["loaded_pair_sha256"].item()) != pair_sha:
        raise ValueError("origin trace does not use the requested source pair")
    report["origin_pair_matches_source"] = True
    if not candidate_trace_path.is_file():
        log = candidate / "physics.log"
        report["candidate_trace_available"] = False
        report["physics_log_tail"] = log.read_text(errors="replace")[-1200:] if log.is_file() else None
    else:
        with np.load(candidate_trace_path, allow_pickle=True) as source:
            candidate_trace = {k: source[k] for k in ("loaded_pair_sha256", "source_frames", "base_world_se2",
                                                        "base_world_se2_target", "base_settled", "authorized_release")}
        if str(candidate_trace["loaded_pair_sha256"].item()) != pair_sha:
            raise ValueError("candidate trace does not use the requested source pair")
        if not np.array_equal(origin_trace["source_frames"], candidate_trace["source_frames"]):
            raise ValueError("origin and candidate source trajectories differ")
        injections = candidate_verdict.get("release_station_xy_injections", [])
        injection = injections[-1] if injections else None
        source_frames = candidate_trace["source_frames"]
        station = None
        if injection:
            station_frame = int(injection["station_source_frame"])
            rows = np.flatnonzero(source_frames == station_frame)
            if len(rows):
                i = int(rows[0])
                requested = np.asarray(injection["offset_world_xy_m"], float)
                settled_rows = np.flatnonzero((source_frames >= station_frame) & candidate_trace["base_settled"])
                arrival = int(settled_rows[0]) if len(settled_rows) else None
                auth_rows = np.flatnonzero(candidate_trace["authorized_release"])
                authorization = int(auth_rows[0]) if len(auth_rows) else None

                def measured_delta(row):
                    return (candidate_trace["base_world_se2"][row, :2]
                            - origin_trace["base_world_se2"][row, :2])

                def commanded_delta(row):
                    return (candidate_trace["base_world_se2_target"][row, :2]
                            - origin_trace["base_world_se2_target"][row, :2])

                station = {
                    "station_target_source_frame": station_frame,
                    "requested_offset_world_xy_m": requested.tolist(),
                    "station_frame_settled_event": bool(candidate_trace["base_settled"][i]),
                    "station_reached": arrival is not None,
                    "first_settled_source_frame": (int(source_frames[arrival]) if arrival is not None else None),
                    "commanded_offset_vs_origin_at_target_m": commanded_delta(i).tolist(),
                    "measured_offset_vs_origin_at_target_m": measured_delta(i).tolist(),
                    "requested_offset_error_at_target_m": float(np.linalg.norm(measured_delta(i) - requested)),
                    "authorization_source_frame": (int(source_frames[authorization]) if authorization is not None else None),
                    "base_settled_at_authorization": (bool(candidate_trace["base_settled"][authorization])
                                                       if authorization is not None else None),
                    "measured_base_to_command_xy_error_at_authorization_m": (
                        float(np.linalg.norm(candidate_trace["base_world_se2"][authorization, :2]
                                              - candidate_trace["base_world_se2_target"][authorization, :2]))
                        if authorization is not None else None),
                    "commanded_offset_vs_origin_at_authorization_m": (
                        commanded_delta(authorization).tolist() if authorization is not None else None),
                    "measured_offset_vs_origin_at_authorization_m": (
                        measured_delta(authorization).tolist() if authorization is not None else None),
                    "requested_offset_error_at_authorization_m": (
                        float(np.linalg.norm(measured_delta(authorization) - requested))
                        if authorization is not None else None),
                }
        rest_records = candidate_verdict.get("released_rest_records", [])
        independent_rest = [r for r in rest_records if r.get("rested") and r.get("support_only_all")
                            and r.get("no_robot_collision") and r.get("no_regrasp")
                            and float(r.get("settle_source_seconds", 0.)) >= 1.]
        report.update({
            "candidate_trace_available": True,
            "candidate_pair_matches_source": True,
            "source_frames_identical": True,
            "requested_xy_offset_m": candidate_verdict.get("release_station_xy_offset_m"),
            "station_arrival": station,
            "release_authorization_source_frames": candidate_verdict.get("release_authorization_source_frames", []),
            "release_event_source_frames": candidate_verdict.get("release_event_source_frames", []),
            "released_rest_verified": candidate_verdict.get("released_rest_verified", 0),
            "independent_load_bearing_rest_1s_count": len(independent_rest),
            "robot_support_collision_frames": candidate_verdict.get("robot_support_collision_frames"),
            "robot_self_collision_frames": candidate_verdict.get("robot_self_collision_frames"),
            "carry_block_reason": candidate_verdict.get("carry_block_reason"),
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin", type=Path, help="Origin control run")
    parser.add_argument("candidate", type=Path, help="XY-offset physical run")
    parser.add_argument("package", type=Path, help="Exact source pair package")
    parser.add_argument("output", type=Path, help="Comparison JSON path")
    args = parser.parse_args()
    print(json.dumps(compare(args.origin, args.candidate, args.package, args.output), indent=2, allow_nan=False))
