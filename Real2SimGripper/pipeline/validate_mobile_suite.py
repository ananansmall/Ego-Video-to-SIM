#!/usr/bin/env python3
"""Run a consistent Stage 0.0 and R1 acceptance recipe over a suite of frozen inputs."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def local(value):
    return (ROOT / value).resolve()


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()



def geometry_files(geometry):
    """Files used by the simulator and renderer, plus explicitly pinned companion assets."""
    names = set(geometry.get("asset_sha256", {}))
    for obj in geometry["objects"].values():
        names.add(obj["mesh"])
        names.update(obj[key] for key in ("collision_mesh", "texture") if obj.get(key))
    for support in geometry["supports"].values():
        names.update(support[key] for key in ("collision_mesh", "visual_mesh") if support.get(key))
    names.update(geometry[key] for key in ("scene_visual", "placement_refinement") if geometry.get(key))
    return sorted(names)


def verify_geometry(package, expected):
    geometry = json.loads((package / "geometry.json").read_text())
    names = geometry_files(geometry)
    if expected is not None and set(expected) != set(names):
        raise ValueError("geometry asset set differs from the suite manifest")
    declared = dict(geometry.get("asset_sha256", {}))
    for obj in geometry["objects"].values():
        if obj.get("mesh_sha256"):
            if declared.get(obj["mesh"], obj["mesh_sha256"]) != obj["mesh_sha256"]:
                raise ValueError(f"conflicting package hashes for {obj['mesh']}")
            declared[obj["mesh"]] = obj["mesh_sha256"]
    for name in names:
        path = package / name
        if not path.is_file():
            raise ValueError(f"missing geometry asset: {path}")
        hashes = [source[name] for source in (expected, declared) if source is not None and name in source]
        if hashes:
            actual = digest(path)
            if any(value != actual for value in hashes):
                raise ValueError(f"geometry asset SHA-256 mismatch: {name} (actual {actual})")
    return len(names)


def run_command(command, log):
    with log.open("w") as stream:
        stream.write(shlex.join(map(str, command)) + "\n")
        stream.flush()
        result = subprocess.run(list(map(str, command)), cwd=ROOT, env=dict(os.environ, R1_OUTPUT_DIR=str(log.parent)), stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    return result.returncode


def promotion_blockers(spec, case, stage0, video, package, registered, args, preflight_exit):
    promotion = spec.get("promotion")
    if not isinstance(promotion, dict):
        blockers = []
        if preflight_exit != 0:
            blockers.append(f"Stage 0.0 exited with status {preflight_exit}")
        blockers.append("no fresh Stage1 promotion inputs are declared; the case package is historical")
        return blockers, None
    blockers = []
    if preflight_exit != 0:
        blockers.append(f"Stage 0.0 exited with status {preflight_exit}")
    fields = ("retarget_package", "contact_windows", "execution_events", "station_approval")
    missing = [field for field in fields if not promotion.get(field)]
    if missing:
        blockers.append("missing promotion inputs: " + ", ".join(missing))
        return blockers, None
    paths = {field: local(promotion[field]) for field in fields}
    retarget = paths["retarget_package"]
    windows_path = paths["contact_windows"]
    events_path = paths["execution_events"]
    approval_path = paths["station_approval"]
    for label, path in (("Stage1 retarget pair", retarget / "paired_targets.npz"),
                        ("Stage1 geometry", retarget / "geometry.json"),
                        ("contact windows", windows_path), ("execution events", events_path),
                        ("station approval", approval_path)):
        if not path.is_file():
            blockers.append(f"missing {label}: {path}")
    metrics_path = case / "preflight" / "stage0_0_render_metrics.json"
    csv_path = case / "preflight" / "stage0_0_frame_errors.csv"
    stations_path = (local(promotion["contact_stations"]) if promotion.get("contact_stations")
                     else case / "preflight" / "contact_stations.json")
    for label, path in (("Stage0.0 metrics", metrics_path), ("Stage0.0 target/base/joint CSV", csv_path),
                        ("Stage0.0 contact stations", stations_path)):
        if not path.is_file():
            blockers.append(f"missing {label}: {path}")
    if blockers:
        return blockers, None
    try:
        metrics = json.loads(metrics_path.read_text())
        stations = json.loads(stations_path.read_text())
        approval = json.loads(approval_path.read_text())
        windows = json.loads(windows_path.read_text())
        events = json.loads(events_path.read_text())
        with csv_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, json.JSONDecodeError, csv.Error) as exc:
        return [f"cannot read promotion evidence: {exc}"], None
    if approval.get("status") != "accepted":
        blockers.append("station approval status is not accepted")
    if not isinstance(stations, list) or not stations:
        blockers.append("approved contact-station track is empty")
    elif approval.get("approved_station_indices") != list(range(len(stations))):
        blockers.append("approval does not cover every contact station")
    if metrics.get("mode") != "kinematic_only" or metrics.get("stage") != "0.0":
        blockers.append("metrics are not from a Stage0.0 kinematic preflight")
    preflight_metrics = metrics.get("preflight") or {}
    if preflight_metrics.get("negative_body_proxy_clearance_rows") != 0:
        blockers.append("Stage0.0 station track has missing or negative body-proxy clearance evidence")
    if not rows:
        blockers.append("Stage0.0 CSV does not cover the source timeline")
    # Apply the existing Stage 2 black/red gate before promotion; this adds no new limits.
    residuals = [(metrics.get("pad_fk_position_error_mm"), 30., 60., "position"),
                 (metrics.get("pad_fk_orientation_error_deg"), 12., 25., "SO(3) orientation")]
    bimanual = metrics.get("bimanual") or {}
    if bimanual.get("left_fk_valid_rows"):
        residuals.extend([(bimanual.get("left_target_to_fk_mm"), 30., 60., "left position"),
                          (bimanual.get("left_target_to_fk_deg"), 12., 25., "left SO(3) orientation")])
    for summary, p95_limit, max_limit, label in residuals:
        try:
            p95, maximum = float(summary["p95"]), float(summary["max"])
            if not math.isfinite(p95) or not math.isfinite(maximum):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            blockers.append(f"Stage0.0 {label} P95/max residual evidence is missing or invalid")
        else:
            if p95 > p95_limit or maximum > max_limit:
                blockers.append(f"Stage0.0 {label} residual exceeds the existing promotion gate "
                                f"(P95 {p95_limit:g}, max {max_limit:g})")
    required = ([f"base_fk_{axis}" for axis in ("x_m", "y_m", "yaw_rad")] +
                [f"{group}_joint_{i}_rad" for group, count in (("right_arm", 6), ("torso", 4))
                 for i in range(1, count + 1)])
    if rows:
        if any(key not in rows[0] for key in required + ["source_frame"]):
            blockers.append("Stage0.0 CSV is missing base or joint columns")
        else:
            try:
                frames = [int(row["source_frame"]) for row in rows]
                values = [[float(row[key]) for key in required] for row in rows]
                if any(not math.isfinite(value) for row in values for value in row):
                    blockers.append("Stage0.0 base or joint track contains non-finite values")
                if any(b <= a for a, b in zip(frames, frames[1:])):
                    blockers.append("Stage0.0 CSV source frames are not strictly increasing")
                import numpy as np

                with np.load(stage0, allow_pickle=False) as trace:
                    trace_frames = [int(frame) for frame in trace["src_frames"]]
                    if "T_world_pad_left" in trace:
                        valid = trace["left_pad_valid"]
                        if valid.shape != (len(trace_frames),) or int(np.count_nonzero(valid)) != bimanual.get("left_fk_valid_rows"):
                            blockers.append("Stage0.0 left FK evidence does not cover the valid source targets")
                if frames != trace_frames:
                    blockers.append("Stage0.0 CSV source frames do not exactly match the trace timeline")
                frame_rows = {frame: row for frame, row in zip(frames, rows)}
                covered_ranges = []
                if isinstance(stations, list):
                    for station in stations:
                        base = station.get("base", [])
                        ranges = station.get("ranges", [])
                        evidence = station.get("evidence", [])
                        if len(base) != 3 or not ranges or not evidence:
                            blockers.append("contact station lacks a base, covered ranges, or evidence")
                            continue
                        if not all(math.isfinite(float(value)) for value in base):
                            blockers.append("contact station base is non-finite")
                            continue
                        if any(not math.isfinite(float(item.get("gap_mm", float("nan")))) or
                               float(item.get("gap_mm", -1)) < 0 for item in evidence):
                            blockers.append("contact station evidence has missing or negative body clearance")
                        for begin, finish in ranges:
                            covered_ranges.append((int(begin), int(finish)))
                            covered = [frame_rows[frame] for frame in frames
                                       if int(begin) <= frame <= int(finish)]
                            if not covered:
                                blockers.append("contact station range has no Stage0.0 source frames")
                                continue
                            for row in covered:
                                xy = [float(row["base_fk_x_m"]), float(row["base_fk_y_m"])]
                                yaw = float(row["base_fk_yaw_rad"])
                                yaw_error = abs(math.atan2(math.sin(yaw - float(base[2])),
                                                           math.cos(yaw - float(base[2]))))
                                if (any(not math.isclose(a, float(b), rel_tol=0., abs_tol=1e-9)
                                        for a, b in zip(xy, base[:2])) or yaw_error > 1e-9):
                                    blockers.append("Stage0.0 base track does not hold the approved station")
                                    break
                for window in windows.get("windows", []):
                    span = window.get("source_frames", [window.get("first_frame"), window.get("last_frame")])
                    if len(span) != 2:
                        blockers.append(f"contact window has an invalid source-frame range: {window.get('window_id')}")
                        continue
                    window_frames = [frame for frame in frames
                                     if int(span[0]) <= frame <= int(span[1])]
                    if not window_frames or not all(any(a <= frame <= b for a, b in covered_ranges)
                                                    for frame in window_frames):
                        blockers.append(f"contact station does not cover window {window.get('window_id')}")
                source_range = metrics.get("source_frame_first_last", [None, None])
                if (len(rows) != metrics.get("frames_requested") or
                        len(rows) != metrics.get("frames_rendered") or
                        frames[0] != source_range[0] or frames[-1] != source_range[-1]):
                    blockers.append("Stage0.0 metrics and target/base/joint CSV coverage differ")
                initial = approval.get("initial", {})
                if (initial.get("source_frame") != frames[0] or not initial.get("station_id") or
                        len(initial.get("base_world_se2", [])) != 3 or
                        len(initial.get("arm_joints_rad", [])) != 10):
                    blockers.append("approval lacks the initial station and 10-joint seed")
                else:
                    first_base = [float(rows[0][f"base_fk_{axis}"]) for axis in ("x_m", "y_m", "yaw_rad")]
                    first_q = [float(rows[0][f"{group}_joint_{i}_rad"])
                                for group, count in (("right_arm", 6), ("torso", 4))
                                for i in range(1, count + 1)]
                    if (any(not math.isclose(a, b, rel_tol=0., abs_tol=1e-9)
                            for a, b in zip(first_base, initial["base_world_se2"])) or
                            any(not math.isclose(a, b, rel_tol=0., abs_tol=1e-9)
                                for a, b in zip(first_q, initial["arm_joints_rad"]))):
                        blockers.append("approved initial base/joint seed differs from Stage0.0 CSV")
            except (OSError, ValueError, TypeError, IndexError, KeyError):
                blockers.append("Stage0.0 trace/CSV or initial station/joint approval is malformed")
    try:
        identities = {
            "source_video": digest(video), "stage0_trace": digest(stage0),
            "preflight_metrics": digest(metrics_path), "stage0_0_csv": digest(csv_path),
            "contact_stations": digest(stations_path),
            "stage1_template_pair": digest(retarget / "paired_targets.npz"),
            "contact_windows": digest(windows_path), "execution_events": digest(events_path),
        }
        world_path = windows_path.parent / windows["world_registration_evidence"]
        if (not world_path.is_file() or
                digest(world_path) != windows.get("world_registration_sha256")):
            blockers.append("native world-registration evidence hash is missing or changed")
        if windows.get("source_video_sha256") != identities["source_video"]:
            blockers.append("contact windows reference a different source video")
        if windows.get("stage0_sha256") != identities["stage0_trace"]:
            blockers.append("contact windows reference a different Stage0 trace")
        if windows.get("template_pair_sha256") != identities["stage1_template_pair"]:
            blockers.append("contact windows reference a different Stage1 template pair")
        if events.get("source_video_sha256") != identities["source_video"]:
            blockers.append("execution events reference a different source video")
        if metrics.get("trace_sha256") != identities["stage0_trace"]:
            blockers.append("Stage0.0 metrics reference a different trace")
        if metrics.get("package_sha256") != identities["stage1_template_pair"]:
            blockers.append("Stage0.0 metrics reference a different Stage1 template pair")
        receipt_hashes = approval.get("sha256", {})
        for key, value in identities.items():
            if receipt_hashes.get(key) != value:
                blockers.append(f"station approval {key} SHA-256 is missing or changed")
    except (OSError, KeyError, TypeError) as exc:
        blockers.append(f"cannot verify promotion identities: {exc}")
    return blockers, {"retarget_package": retarget, "contact_windows": windows_path,
                      "execution_events": events_path, "stage0_csv": csv_path}


def valid_stage2_handoff(stage1_manifest, stage1_pair, handoff_manifest,
                         stage2_pair, seed, stage0_csv):
    handoff = handoff_manifest.get("execution_handoff", {})
    return (stage1_manifest.get("pair_sha256") == digest(stage1_pair) and
            handoff_manifest.get("native_pair_sha256") == stage1_manifest.get("pair_sha256") and
            handoff_manifest.get("pair_sha256") == digest(stage2_pair) and
            handoff.get("seed_sha256") == digest(seed) and
            handoff.get("stage0_ik_csv_sha256") == digest(stage0_csv))


def validate_case(name, spec, args):
    case = args.out / name
    case.mkdir()
    stage0 = local(spec["stage0"])
    historical_package = local(spec["package"])
    promotion = spec.get("promotion")
    package = (local(promotion.get("retarget_package", spec["package"]))
               if isinstance(promotion, dict) else historical_package)
    video = local(spec["video"])
    camera = local(spec["source_cameras"]) if spec.get("source_cameras") else None
    registered = local(spec["registered_cameras"]) if spec.get("registered_cameras") else None
    results = {"case": name, "stage0": str(stage0), "package": str(historical_package),
               "preflight_package": str(package), "video": str(video),
               "source_cameras": str(camera) if camera else None,
               "registered_cameras": str(registered) if registered else None}
    if args.phase in ("preflight", "both"):
        cmd = [sys.executable, ROOT/"pipeline/agent3/stage0/stage0_render.py",
               "--ik-preflight", "--whole-body", "--speed", ".5", "--trace", stage0,
               "--package", package, "--video", video, "--out", case/"preflight"]
        if registered or camera:
            cmd += ["--source-cameras", registered or camera]
            if args.follow_camera:
                cmd.append("--follow-camera")
        if args.plan_camera_stance and registered:
            cmd.append("--plan-camera-stance")
        results["preflight_exit"] = run_command(cmd, case/"preflight.log")
    if args.phase == "preflight":
        results["execution_status"] = "preflight_only"
    if args.phase == "both" and not args.regression_replay:
        blockers, accepted = promotion_blockers(spec, case, stage0, video, package, registered, args,
                                                  results.get("preflight_exit", 1))
        if blockers:
            results["execution_status"] = ("blocked_preflight" if results.get("preflight_exit", 1)
                                            else "blocked_unverified")
            results["promotion_blockers"] = blockers
        else:
            stage1 = case/"stage1"
            stage1_cmd = [sys.executable, ROOT/"pipeline/agent3/stage1/merge_agile_contact_windows.py",
                          accepted["retarget_package"], accepted["contact_windows"], stage1,
                          "--stage0", stage0, "--video", video]
            results["stage1_exit"] = run_command(stage1_cmd, case/"stage1.log")
            if results["stage1_exit"]:
                results["execution_status"] = "blocked_stage1"
                results["promotion_blockers"] = ["fresh Stage1 merge failed; Stage2 was not built"]
            else:
                try:
                    stage1_manifest = json.loads((stage1/"agile_pair_manifest.json").read_text())
                    stage1_pair = stage1/"paired_targets.npz"
                    valid_stage1 = (stage1_manifest.get("pair_sha256") == digest(stage1_pair) and
                                   stage1_manifest.get("stage0_sha256") == digest(stage0) and
                                   stage1_manifest.get("source_video_sha256") == digest(video) and
                                   stage1_manifest.get("template_pair_sha256") == digest(
                                       accepted["retarget_package"]/"paired_targets.npz") and
                                   stage1_manifest.get("window_spec_sha256") == digest(accepted["contact_windows"]))
                except (OSError, json.JSONDecodeError, KeyError):
                    valid_stage1 = False
                if not valid_stage1:
                    results["execution_status"] = "blocked_stage1_identity"
                    results["promotion_blockers"] = ["fresh Stage1 pair identity does not match accepted inputs"]
                else:
                    alignment = stage1_manifest.get("grasp_alignment") or {}
                    confirmed = int(alignment.get("confirmed_rows", 0))
                    aligned = int(alignment.get("aligned_rows", 0))
                    if not confirmed or aligned != confirmed:
                        results["execution_status"] = "blocked_stage1_contact"
                        results["promotion_blockers"] = [
                            f"Stage1 contact geometry aligns {aligned}/{confirmed} confirmed grasp rows; Stage2 was not built"]
                        (case/"result.json").write_text(json.dumps(results, indent=2) + "\n")
                        return results
                    stage2_package = case/"stage2-package"
                    stage2_cmd = [sys.executable, ROOT/"scripts/analysis/prepare_execution_handoff.py",
                                  "--package", stage1, "--stage0-trace", stage0,
                                  "--stage0-csv", accepted["stage0_csv"],
                                  "--events", accepted["execution_events"], "--out", stage2_package]
                    results["stage2_handoff_exit"] = run_command(stage2_cmd, case/"stage2-handoff.log")
                    if results["stage2_handoff_exit"]:
                        results["execution_status"] = "blocked_stage2_handoff"
                        results["promotion_blockers"] = ["fresh Stage2 handoff build failed; physics was not run"]
                    else:
                        try:
                            handoff_manifest = json.loads((stage2_package/"agile_pair_manifest.json").read_text())
                            stage2_pair = stage2_package/"paired_targets.npz"
                            seed = stage2_package/"execution_seed.npz"
                            valid_stage2 = valid_stage2_handoff(
                                stage1_manifest, stage1_pair, handoff_manifest, stage2_pair, seed,
                                accepted["stage0_csv"])
                        except (OSError, json.JSONDecodeError, KeyError):
                            valid_stage2 = False
                        if not valid_stage2:
                            results["execution_status"] = "blocked_stage2_identity"
                            results["promotion_blockers"] = [
                                "fresh Stage2 pair/seed identity does not match Stage1 and accepted q track"]
                        else:
                            out = case/"execution"
                            (out/"stage0").mkdir(parents=True)
                            (out/"stage0/stage0_trace.npz").symlink_to(stage0)
                            (out/"stage0/render").mkdir()
                            shutil.copy2(accepted["stage0_csv"], out/"stage0/render/stage0_frame_errors.csv")
                            runner_args = args.runner_args
                            if args.follow_camera and (registered or camera):
                                runner_args = shlex.join(a for a in shlex.split(runner_args) if a != "--no-head-ik")
                            cmd = [sys.executable, ROOT/"pipeline/video_to_r1.py", "--video", video,
                                   "--package", stage2_package, "--out", out, "--r1-py", sys.executable,
                                   "--runner", ROOT/"pipeline/agent3/stage2/replay_multicontact.py",
                                   "--runner-args", runner_args, "--stages", "physics", "audit", "compose", "report"]
                            if args.follow_camera and (registered or camera):
                                cmd.append("--follow-camera")
                            if camera:
                                cmd += ["--source-cameras", camera]
                            if registered:
                                cmd += ["--registered-cameras", registered]
                            results["physics_pipeline_exit"] = run_command(cmd, case/"physics.log")
                            results["execution_status"] = "fresh_stage1_stage2_ran"
                            results["stage1_package"] = str(stage1)
                            results["stage2_package"] = str(stage2_package)
    if args.phase in ("physics", "both") and (args.phase == "physics" or args.regression_replay):
        out = case/"execution"
        (out/"stage0").mkdir(parents=True)
        (out/"stage0/stage0_trace.npz").symlink_to(stage0)
        runner_args = args.runner_args
        if args.follow_camera and (registered or camera):
            runner_args = shlex.join(a for a in shlex.split(runner_args) if a != "--no-head-ik")
        cmd = [sys.executable, ROOT/"pipeline/video_to_r1.py", "--video", video,
               "--package", historical_package, "--out", out, "--r1-py", sys.executable, "--runner",
               ROOT/"pipeline/agent3/stage2/replay_multicontact.py", "--runner-args", runner_args,
               "--stages", "physics", "audit", "compose", "report"]
        if args.follow_camera and (registered or camera):
            cmd.append("--follow-camera")
        if camera:
            cmd += ["--source-cameras", camera]
        if registered:
            cmd += ["--registered-cameras", registered]
        results["registered_cameras"] = str(registered) if registered else None
        results["physics_pipeline_exit"] = run_command(cmd, case/"physics.log")
        results["execution_status"] = "historical_regression_replay"
    (case/"result.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def check_case_inputs(spec):
    promotion = spec.get("promotion")
    package = (local(promotion.get("retarget_package", spec["package"]))
               if isinstance(promotion, dict) else local(spec["package"]))
    inputs = {"stage0": local(spec["stage0"]), "video": local(spec["video"]),
              "pair": package/"paired_targets.npz", "geometry": package/"geometry.json"}
    if spec.get("source_cameras"):
        inputs["source_cameras"] = local(spec["source_cameras"])
    if spec.get("registered_cameras"):
        inputs["registered_cameras"] = local(spec["registered_cameras"])
    for key, path in inputs.items():
        if not path.is_file():
            raise ValueError(f"missing {key}: {path}")
    for key, expected in spec.get("sha256", {}).items():
        if key not in inputs:
            raise ValueError(f"unrecognized input checksum key: {key}")
        actual = digest(inputs[key])
        if actual != expected:
            raise ValueError(f"{key} SHA-256 mismatch: expected {expected}, got {actual}")
    return verify_geometry(package, spec.get("geometry_assets_sha256"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    output = ap.add_mutually_exclusive_group()
    output.add_argument("--run-root", type=Path, help="allocate a unique batch here after verifying inputs")
    output.add_argument("--out", type=Path, help="empty or new output directory")
    ap.add_argument("--check-inputs", action="store_true", help="verify suite inputs without running or writing outputs")
    ap.add_argument("--phase", choices=("preflight", "physics", "both"), default="both")
    ap.add_argument("--regression-replay", action="store_true",
                    help="explicitly replay the manifest's frozen pair as a historical regression")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--follow-camera", action="store_true",
                    help="Use the source camera as a soft IK target in preflight and execution when a track is supplied")
    ap.add_argument("--plan-camera-stance", action="store_true",
                    help="Preview camera-side stations for cases with registered poses; execution keeps the supplied pair")
    ap.add_argument("--runner-args", help="override the shared physics arguments in the manifest")
    args = ap.parse_args()
    if args.plan_camera_stance and args.phase not in ("preflight", "both"):
        ap.error("--plan-camera-stance requires Stage0.0 preflight")
    if args.phase == "physics" and not args.regression_replay:
        ap.error("physics-only uses the manifest's frozen pair; pass --regression-replay explicitly")
    if args.regression_replay and args.phase == "preflight":
        ap.error("--regression-replay requires --phase physics or both")
    if args.out is None and args.run_root is None and not args.check_inputs:
        ap.error("--out or --run-root is required for a replay")
    data = json.loads(args.manifest.read_text())
    if args.runner_args is None:
        runner_args = data.get("runner_args", [])
        if not isinstance(runner_args, list) or not all(isinstance(arg, str) for arg in runner_args):
            ap.error("manifest runner_args must be a list of strings")
        physics_config = data.get("physics_config")
        if physics_config:
            path = local(physics_config)
            if not path.is_file():
                ap.error(f"missing shared physics config: {path}")
            runner_args = [*runner_args, "--config", str(path)]
        args.runner_args = shlex.join(runner_args)
    cases = data["cases"]
    if not cases or args.jobs < 1:
        ap.error("a nonempty case list and positive worker count are required")
    failed_inputs = 0
    for name, spec in cases.items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            ap.error(f"invalid case name: {name}")
        try:
            count = check_case_inputs(spec)
        except (OSError, ValueError, KeyError) as exc:
            if not args.check_inputs:
                ap.error(f"{name}: {exc}")
            print(f"{name}: FAIL: {exc}", file=sys.stderr)
            failed_inputs += 1
            continue
        if args.check_inputs:
            print(f"{name}: {count} geometry asset files checked")
    if args.check_inputs:
        if failed_inputs:
            print(f"Checked {len(cases)} cases: {failed_inputs} failed input validation", file=sys.stderr)
            return 2
        print(f"Checked {len(cases)} cases: files and configured SHA-256 digests match")
        return 0
    if args.run_root is not None:
        args.run_root.mkdir(parents=True, exist_ok=True)
        args.out = Path(tempfile.mkdtemp(prefix="five.", dir=args.run_root))
        print(f"Run output: {args.out}", flush=True)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        ap.error(f"output directory must be empty: {args.out}")
    try:
        with (args.out/"suite.json").open("x") as stream:
            json.dump({"manifest": data, "phase": args.phase, "runner_args": args.runner_args,
                       "regression_replay": args.regression_replay}, stream, indent=2)
            stream.write("\n")
    except FileExistsError:
        ap.error(f"output directory is in use: {args.out}")
    # Give each case a separate directory, receipt and failure log. Every case
    # receives the same solver and physics flags.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(validate_case, name, spec, args) for name, spec in cases.items()]
        results = [future.result() for future in futures]
    (args.out/"results.json").write_text(json.dumps(results, indent=2) + "\n")
    return int(any(r.get("preflight_exit", 0) or r.get("physics_pipeline_exit", 0) or
                   r.get("execution_status", "").startswith("blocked") for r in results))


if __name__ == "__main__":
    sys.exit(main())
