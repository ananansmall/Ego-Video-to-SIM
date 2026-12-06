#!/usr/bin/env python3
"""Evaluate A4.1 placement replays against their same-case zero controls."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def render_path(path, repo):
    path, repo = Path(path).resolve(), Path(repo).resolve()
    try:
        return str(path.relative_to(repo))
    except ValueError:
        return str(path)


def scalar_text(value):
    return str(value.item()) if hasattr(value, "item") else str(value)


def point_support_xy_mm(point, support):
    delta = np.asarray(point, float)[:2] - np.asarray(support["center"], float)[:2]
    yaw = float(support.get("yaw", 0.))
    c, s = np.cos(yaw), np.sin(yaw)
    return (np.array([[c, s], [-s, c]]) @ delta * 1000.).tolist()


def inspect_rest(verdict, trace, pair, geometry, mesh_center, rest_span_mm):
    rests = [r for r in verdict.get("released_rest_records", []) if r.get("rested")]
    if not rests:
        return None
    record = rests[0]
    frames = trace["source_frames"]
    releases = trace["release_event_indices"]
    release_frame = int(record["release_source_frame"])
    matches = [int(i) for i in releases if int(frames[int(i)]) == release_frame]
    if not matches:
        return None
    event = matches[0]
    start_after = event + 1
    withdrawal = np.flatnonzero(trace["withdrawal_clear"][start_after:])
    if not len(withdrawal):
        return None
    episode_start = start_after + int(withdrawal[0])
    support_id = str(trace["support_ids"][event])
    interrupted = np.flatnonzero(
        trace["regrasp_contact"][episode_start:] |
        (trace["support_ids"][episode_start:] != support_id))
    episode_end = episode_start + int(interrupted[0]) if len(interrupted) else len(frames)
    steps = trace["physics_substeps"].astype(int)
    support_only = ((trace["support_only_substeps"] == steps) &
                    (trace["support_collision_substeps"] == 0))
    from contact_replay_policy import independent_rest_window
    window = independent_rest_window(
        steps[episode_start:episode_end], support_only[episode_start:episode_end],
        trace["actual_object"][episode_start:episode_end, :3, 3], rest_span_mm / 1000.)
    if window is None:
        return None
    start, end = episode_start + window[0], episode_start + window[1]
    if int(frames[start]) != int(record["settle_start_source_frame"]):
        return None
    poses = trace["actual_object"][start:end]
    centers = poses[:, :3, :3] @ mesh_center + poses[:, :3, 3]
    center_world = np.mean(centers, axis=0)
    support = geometry["supports"].get(support_id)
    center_support = point_support_xy_mm(center_world, support) if support else None
    target_source_frame = int(frames[start])
    pair_frames = pair["src_frames"]
    target_row = int(np.argmin(np.abs(pair_frames - target_source_frame)))
    target_pose = pair["T_world_object"][target_row]
    target_center_world = target_pose[:3, :3] @ mesh_center + target_pose[:3, 3]
    target_support = point_support_xy_mm(target_center_world, support) if support else None
    goal_error = (np.asarray(center_support) - np.asarray(target_support)).tolist() if support else None
    return {
        "support_id": support_id,
        "release_source_frame": release_frame,
        "start_source_frame": int(frames[start]),
        "end_source_frame": int(frames[end - 1]),
        "duration_seconds": float(steps[start:end].sum() / 250.),
        "position_span_mm": float(record["position_span_mm"]),
        "support_only_all": bool(record["support_only_all"]),
        "no_robot_collision": bool(record["no_robot_collision"]),
        "no_regrasp": bool(record["no_regrasp"]),
        "rested": True,
        "center_definition": "triangle-area-weighted collision-mesh surface centroid, averaged over the first validated rest window",
        "object_center_world_m": center_world.tolist(),
        "object_center_support_xy_mm": center_support,
        "target_source_frame": target_source_frame,
        "target_center_support_xy_mm": target_support,
        "goal_displacement_error_support_xy_mm": goal_error,
        "goal_displacement_error_norm_mm": None if goal_error is None else float(np.linalg.norm(goal_error)),
    }


def inspect_run(repo, batch, suite, case, variant, rest_span_mm, lock_tolerance_mm):
    work = batch / case / variant
    package, physics = work / "package", work / "physics"
    timing = read_json(work / "timings.json") or {}
    augmentation = read_json(package / "augmentation.json") or {}
    verdict = read_json(physics / "verdict.json")
    audit = read_json(physics / "contact_replay_audit.json")
    evidence = repo / "outputs/regression/five-intake-20261202" / case / "episode/evidence"
    source_case = suite["cases"][case]
    source_pair = source_case["sha256"]["pair"]
    source_pair_file = sha256(repo / source_case["package"] / "paired_targets.npz")
    source_geometry = source_case["sha256"]["geometry"]
    source_geometry_file = sha256(repo / source_case["package"] / "geometry.json")
    source_trace = sha256(evidence / "multicontact_trace.npz")
    pair_path = package / "paired_targets.npz"
    pair_sha = sha256(pair_path)
    loaded_verdict = None if verdict is None else verdict.get("loaded_pair_sha256")
    trace_path = physics / "multicontact_trace.npz"
    trace, trace_loaded = None, None
    pair, geometry, rest = None, None, None
    mesh_center = None
    if pair_path.is_file() and (package / "geometry.json").is_file():
        pair = np.load(pair_path, allow_pickle=False)
        geometry = json.loads((package / "geometry.json").read_text())
        object_id = str(pair["object_ids"][0])
        object_meta = geometry["objects"][object_id]
        mesh_path = package / object_meta.get("collision_mesh", object_meta["mesh"])
        mesh_center = np.asarray(trimesh.load(mesh_path, force="mesh", process=False).centroid, float)
    if trace_path.is_file():
        trace = np.load(trace_path, allow_pickle=False)
        trace_loaded = scalar_text(trace["loaded_pair_sha256"])
    if trace is not None and pair is not None and verdict is not None and geometry is not None:
        rest = inspect_rest(verdict, trace, pair, geometry, mesh_center, rest_span_mm)
    expected_shift = augmentation.get("shift_support_xy_mm", timing.get("shift_mm"))
    if expected_shift is not None and len(expected_shift) == 2:
        expected_shift = [float(x) for x in expected_shift]
    variant_loaded = pair_sha
    hash_verified = bool(pair_sha and loaded_verdict == pair_sha and trace_loaded == pair_sha)
    run_status = timing.get("status", "incomplete")
    passed = (run_status == "executed_and_audited" and hash_verified and verdict is not None and audit is not None and trace is not None) if timing else None
    hard = {} if verdict is None else verdict.get("hard_gates", {})
    carry = [] if audit is None else audit.get("carry", [])
    slip_values = [float(c["slip_max_mm"]) for c in carry if c.get("slip_max_mm") is not None]
    slip_max = max(slip_values) if slip_values else None
    release_frame = None if verdict is None or not verdict.get("release_authorization_source_frames") else int(verdict["release_authorization_source_frames"][0])
    open_frame = None if verdict is None or not verdict.get("measured_open_source_frames") else int(verdict["measured_open_source_frames"][0])
    load_order = {"authorization_source_frame": release_frame, "measured_open_source_frame": open_frame,
                  "measured_open_after_authorization": None if release_frame is None or open_frame is None else open_frame > release_frame,
                  "pre_open_held_support_impulse_ns": None, "load_bearing_before_open": None}
    if trace is not None and release_frame is not None:
        frames = trace["source_frames"]
        events = [int(i) for i in trace["release_event_indices"] if int(frames[int(i)]) == release_frame]
        openings = [] if not events else np.flatnonzero(trace["measured_opening"][events[0]:])
        if events:
            event = events[0]
            load = trace["held_support_impulse"][max(0, event - 2):event + 1]
            measured_open_idx = event + int(openings[0]) if len(openings) else None
            load_order["pre_open_held_support_impulse_ns"] = load.tolist()
            load_order["support_id"] = str(trace["support_ids"][event])
            load_order["load_bearing_before_open"] = (bool(np.any(load > 0.)) and
                measured_open_idx is not None and measured_open_idx > event)
            if measured_open_idx is not None:
                load_order["measured_open_source_frame"] = int(frames[measured_open_idx])
                load_order["measured_open_after_authorization"] = measured_open_idx > event
    premature = hard.get("premature_transport_rows", verdict.get("premature_transport_frames") if verdict else None)
    if premature is None and verdict is not None:
        premature = int(np.asarray(trace["premature_transport_rows"]).sum()) if trace is not None and "premature_transport_rows" in trace.files else None
    lock_motion = None
    if trace is not None and "transport_lock_rows" in trace and "base_se2" in trace:
        from contact_replay_policy import locked_xy_drift_mm
        locked = trace["transport_lock_rows"]
        if locked.any():
            drift = locked_xy_drift_mm(trace["base_se2"], locked)
            if np.isfinite(drift[locked]).all():
                peak = int(np.nanargmax(drift))
                lock_motion = dict(tolerance_mm=lock_tolerance_mm, max_mm=float(drift[peak]),
                                   peak_source_frame=int(trace["source_frames"][peak]),
                                   rows_above_tolerance=int(np.sum(drift > lock_tolerance_mm)))
    checks = {
        "physics_and_audit_completed": passed,
        "loaded_pair_hash_matches_variant": hash_verified if pair_sha else None,
        "lift_confirmed": hard.get("lift_confirmed"),
        "transport_confirmed": None if hard.get("transport_confirmed_rows") is None else int(hard["transport_confirmed_rows"]) > 0,
        "locked_base_xy_within_tolerance": None if lock_motion is None else lock_motion["rows_above_tolerance"] == 0,
        "carry_slip_at_most_10_mm_pilot_rule": None if slip_max is None else slip_max <= 10.,
        "load_bearing_before_measured_open": load_order["load_bearing_before_open"],
        "measured_open_after_authorization": None if release_frame is None or open_frame is None else open_frame > release_frame,
        "first_validated_independent_rest": rest is not None,
        "rest_span_at_most_configured_limit": None if rest is None else rest["position_span_mm"] <= rest_span_mm,
        "rest_without_robot_collision": None if rest is None else rest["no_robot_collision"],
        "rest_without_regrasp": None if rest is None else rest["no_regrasp"],
        "no_robot_support_collision": None if hard.get("robot_support_collision_frames") is None else int(hard["robot_support_collision_frames"]) == 0,
        "no_gated_self_collision": None if hard.get("self_collision_gate_frames") is None else int(hard["self_collision_gate_frames"]) == 0,
        "torso_within_hard_limits": hard.get("torso_pitch_within_hard_limits"),
        "joint_limits_ok": hard.get("joint_limits_ok"),
    }
    if any(value is False for value in checks.values()):
        quality = False
    elif any(value is None for value in checks.values()):
        quality = None
    else:
        quality = True
    return {
        "case": case,
        "variant": variant,
        "requested_shift_support_xy_mm": expected_shift,
        "source_evidence_dir": render_path(evidence, repo),
        "source_video_sha256": source_case["sha256"]["video"],
        "pair_identity": {
            "source_pair_manifest_sha256": source_pair,
            "source_parent_pair_file_sha256": source_pair_file,
            "parent_pair_sha256": augmentation.get("parent_pair_sha256", source_pair),
            "variant_pair_sha256": variant_loaded,
            "loaded_pair_sha256_verdict": loaded_verdict,
            "loaded_pair_sha256_trace": trace_loaded,
            "parent_trace_sha256": augmentation.get("parent_trace_sha256", source_trace),
            "source_geometry_manifest_sha256": source_geometry,
            "source_parent_geometry_file_sha256": source_geometry_file,
            "parent_geometry_sha256": augmentation.get("parent_geometry_sha256", source_geometry),
            "source_parent_trace_file_sha256": source_trace,
            "pair_hash_verified": hash_verified if pair_sha else None,
            "zero_offset_exact_parent_hash": (pair_sha == source_pair) if variant == "zero" and pair_sha else None,
        },
        "evidence_paths": {
            "source_video": source_case["video"],
            "source_compose_identity": render_path(evidence / "compose.identity.json", repo),
            "source_parent_trace": render_path(evidence / "multicontact_trace.npz", repo),
            "source_parent_pair": source_case["package"] + "/paired_targets.npz",
            "variant_pair": render_path(pair_path, repo) if pair_path.is_file() else None,
            "augmentation_receipt": render_path(package / "augmentation.json", repo) if (package / "augmentation.json").is_file() else None,
            "timings_receipt": render_path(work / "timings.json", repo) if (work / "timings.json").is_file() else None,
            "verdict": render_path(physics / "verdict.json", repo) if (physics / "verdict.json").is_file() else None,
            "trace": render_path(physics / "multicontact_trace.npz", repo) if (physics / "multicontact_trace.npz").is_file() else None,
            "audit": render_path(physics / "contact_replay_audit.json", repo) if (physics / "contact_replay_audit.json").is_file() else None,
        },
        "execution": {
            "status": run_status,
            "failed_phase": timing.get("failed_phase"),
            "error": timing.get("error"),
            "physics_audit_passed": passed,
            "audit_file_present": audit is not None,
            "commit": timing.get("revision"),
            "config": suite["physics_config"],
            "config_sha256": timing.get("config_sha256"),
            "runner_args": suite["runner_args"],
            "replay_runner_args": [*suite["runner_args"], "--config", suite["physics_config"]],
            "case_flags": [],
            "seconds": {
                "builder_wrapper": timing.get("build_seconds"),
                "builder_internal": augmentation.get("build_seconds"),
                "physics": timing.get("physics_seconds"),
                "audit": timing.get("audit_seconds"),
            },
        },
        "physical": {
            "lift_confirmed": hard.get("lift_confirmed"),
            "transport_confirmed_rows": hard.get("transport_confirmed_rows"),
            "unreleased_plan_motion_rows": premature,
            "locked_base_measured_xy_drift": lock_motion,
            "carry_slip_max_mm": slip_max,
            "carry_slip_first_over_10mm_source_frame": next((c.get("first_slip_over_10mm") for c in carry if c.get("first_slip_over_10mm") is not None), None),
            "release_authorization_source_frame": release_frame,
            "measured_open_source_frame": open_frame,
            "release_required_load_bearing": hard.get("release_required_load_bearing"),
            "load_open_order": load_order,
            "rest": rest,
            "robot_support_collision_frames": hard.get("robot_support_collision_frames", None if verdict is None else verdict.get("robot_support_collision_frames")),
            "robot_self_collision_frames": None if verdict is None else verdict.get("robot_self_collision_frames"),
            "gated_self_collision_frames": hard.get("self_collision_gate_frames"),
            "torso_pitch_actual_max_deg": hard.get("torso_pitch_actual_max_deg"),
            "torso_pitch_limit_deg": hard.get("torso_pitch_limit_deg"),
            "torso_within_hard_limits": hard.get("torso_pitch_within_hard_limits"),
            "joint_limits_ok": hard.get("joint_limits_ok"),
        },
        "support_local_comparison": None,
        "candidate_quality_pass": quality,
        "candidate_quality_checks": checks,
        "candidate_quality_failures": [k for k, v in checks.items() if v is False],
        "candidate_quality_unknowns": [k for k, v in checks.items() if v is None],
        "training_positive": None,
        "training_positive_status": "unknown_pending_hdf5_and_target_fidelity_review",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("placement", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, help="write a new review separately from the original batch")
    args = parser.parse_args()
    repo, batch = args.repo.resolve(), args.placement.resolve()
    sys.path.insert(0, str(repo / "pipeline/agent3/stage2"))
    suite = json.loads((repo / "configs/mobile/mobile_suite.json").read_text())
    config = json.loads((repo / suite["physics_config"]).read_text())
    rest_span_mm = float(config.get("verification", {}).get("rest_position_span_mm", 5.))
    cases, variants = ("hoi4d", "ep4"), ("zero", "plus25", "minus25")
    lock_tolerance_mm = float(config.get("transport", {}).get("premature_transport_tolerance_mm", 5.))
    runs = [inspect_run(repo, batch, suite, case, variant, rest_span_mm, lock_tolerance_mm)
            for case in cases for variant in variants]
    by_key = {(r["case"], r["variant"]): r for r in runs}
    for case in cases:
        base = by_key[(case, "zero")]["physical"]["rest"]
        for variant in ("plus25", "minus25"):
            run = by_key[(case, variant)]
            rest = run["physical"]["rest"]
            requested = run["requested_shift_support_xy_mm"]
            if not base or not rest or base["support_id"] != rest["support_id"]:
                run["support_local_comparison"] = None
                continue
            measured = (np.asarray(rest["object_center_support_xy_mm"]) -
                        np.asarray(base["object_center_support_xy_mm"]))
            error = measured - np.asarray(requested)
            run["support_local_comparison"] = {
                "matched_case": case,
                "support_id": rest["support_id"],
                "basis": "variant first validated rest centroid minus same-code zero-control first validated rest centroid, in this support's local XY frame",
                "measured_signed_displacement_mm": measured.tolist(),
                "requested_signed_displacement_mm": requested,
                "signed_displacement_error_mm": error.tolist(),
                "displacement_error_norm_mm": float(np.linalg.norm(error)),
                "near_zero_within_rest_tolerance": bool(np.linalg.norm(measured) <= rest_span_mm),
                "near_zero_threshold_mm": rest_span_mm,
            }
    status_complete = all(r["execution"]["status"] != "incomplete" for r in runs)
    completed = sum(r["execution"]["physics_audit_passed"] is True for r in runs)
    quality_passes = sum(r["candidate_quality_pass"] is True for r in runs)
    quality_fails = sum(r["candidate_quality_pass"] is False for r in runs)
    quality_unknown = sum(r["candidate_quality_pass"] is None for r in runs)
    data = {
        "experiment": "agent4-1 placement variant R1 replay",
        "batch_status": "complete" if status_complete else "in_progress_or_incomplete",
        "batch_path": render_path(batch, repo),
        "method": {
            "source_evidence": "outputs/regression/five-intake-20261202/{hoi4d,ep4}/episode/evidence",
            "suite_config": "configs/mobile/mobile_suite.json",
            "physics_config": suite["physics_config"],
            "runner_args_from_public_suite": suite["runner_args"],
            "replay_cli_args": [*suite["runner_args"], "--config", suite["physics_config"]],
            "case_flags": [],
            "offsets_mm": {"zero": [0, 0], "plus25": [25, 0], "minus25": [-25, 0]},
            "rest_definition": f"first independent_rest_window at 250 Hz with support-only/no-collision rows for >=1 s and <= {rest_span_mm:g} mm 3D span",
            "center_definition": "triangle-area-weighted collision-mesh surface centroid, averaged over validated rest window",
            "support_frame": "subtract geometry.supports[support_id].center.xy and rotate by -yaw",
            "near_zero_definition": f"measured support-local displacement norm <= {rest_span_mm:g} mm (same as rest span tolerance)",
            "carry_slip_threshold_mm": 10.0,
            "carry_slip_threshold_note": "pilot reporting rule from prior diagnostic; not a physics config change",
            "candidate_quality_pass_criteria": [
                "physics and audit completed and loaded pair SHA matches the variant package",
                "lift confirmed and at least one transport-confirmed row",
                "measured XY drift from the start of each continuous transport lock within the configured tolerance; blocked planned motion is logged separately",
                "maximum measured carry slip <= 10 mm (pilot reporting rule)",
                "positive held-support impulse before measured opening, with measured opening strictly after release authorization",
                "first validated independent rest >= 1 s, within configured rest span, without robot collision or regrasp",
                "zero robot-support collisions and zero gated self-collision frames",
                "torso within hard pitch limits and joint limits OK",
            ],
            "training_positive_rule": "not assigned unless candidate_quality_pass, HDF5/export checks, and target-fidelity acceptance are all available; this batch records no such acceptance, so training_positive remains unknown",
        },
        "counts": {
            "runs_expected": len(runs),
            "replays_and_audits_passed": completed,
            "candidate_quality_pass": quality_passes,
            "candidate_quality_fail": quality_fails,
            "candidate_quality_unknown": quality_unknown,
            "training_positive_accepted_exports": 0,
            "training_positive_unknown": len(runs),
        },
        "training_acceptance": {
            "status": "not_assessed",
            "accepted_export_count": 0,
            "hdf5_checked": False,
            "target_fidelity_accepted": None,
            "reason": "This experiment produced R1 physics/audit outputs only; no HDF5 export review or target-fidelity approval was part of the batch.",
        },
        "runs": runs,
    }
    out_path = args.output or batch / "results.json"
    out_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"results": render_path(out_path, repo), "batch_status": data["batch_status"], "counts": data["counts"]}, indent=2))


if __name__ == "__main__":
    main()
