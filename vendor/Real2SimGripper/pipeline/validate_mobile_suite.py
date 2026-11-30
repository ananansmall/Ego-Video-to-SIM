#!/usr/bin/env python3
"""Run a consistent Stage 0.0 and R1 acceptance recipe over a suite of frozen inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def local(value):
    return (ROOT / value).resolve()


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def run_command(command, log):
    with log.open("w") as stream:
        stream.write(shlex.join(map(str, command)) + "\n")
        stream.flush()
        result = subprocess.run(list(map(str, command)), cwd=ROOT, env=dict(os.environ, R1_OUTPUT_DIR=str(log.parent)), stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    return result.returncode


def validate_case(name, spec, args):
    case = args.out / name
    case.mkdir()
    stage0 = local(spec["stage0"])
    package = local(spec["package"])
    video = local(spec["video"])
    camera = local(spec["source_cameras"]) if spec.get("source_cameras") else None
    registered = local(spec["registered_cameras"]) if spec.get("registered_cameras") else None
    results = {"case": name, "stage0": str(stage0), "package": str(package), "video": str(video),
               "source_cameras": str(camera) if camera else None,
               "registered_cameras": str(registered) if registered else None}
    if args.phase in ("preflight", "both"):
        cmd = [sys.executable, ROOT/"pipeline/agent3/stage0/stage0_render.py",
               "--ik-preflight", "--whole-body", "--speed", ".5", "--trace", stage0,
               "--package", package, "--video", video, "--out", case/"preflight"]
        if camera:
            cmd += ["--source-cameras", camera]
        results["preflight_exit"] = run_command(cmd, case/"preflight.log")
    if args.phase in ("physics", "both"):
        out = case / "execution"
        (out/"stage0").mkdir(parents=True)
        (out/"stage0/stage0_trace.npz").symlink_to(stage0)
        cmd = [sys.executable, ROOT/"pipeline/video_to_r1.py", "--video", video,
               "--package", package, "--out", out, "--r1-py", sys.executable, "--runner",
               ROOT/"pipeline/agent3/stage2/replay_multicontact.py", "--runner-args", args.runner_args,
               "--stages", "physics", "audit", "compose", "report"]
        if camera:
            cmd += ["--source-cameras", camera]
        registered = local(spec["registered_cameras"]) if spec.get("registered_cameras") else None
        if registered:
            cmd += ["--registered-cameras", registered]
        results["registered_cameras"] = str(registered) if registered else None
        results["physics_pipeline_exit"] = run_command(cmd, case/"physics.log")
    (case/"result.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, help="empty or new output directory")
    ap.add_argument("--check-inputs", action="store_true", help="verify suite inputs without running or writing outputs")
    ap.add_argument("--phase", choices=("preflight", "physics", "both"), default="both")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--runner-args", help="override the shared physics arguments in the manifest")
    args = ap.parse_args()
    if args.out is None and not args.check_inputs:
        ap.error("--out is required for a replay")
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
    for name, spec in cases.items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            ap.error(f"invalid case name: {name}")
        package = local(spec["package"])
        inputs = {"stage0": local(spec["stage0"]), "video": local(spec["video"]),
                  "pair": package/"paired_targets.npz", "geometry": package/"geometry.json"}
        if spec.get("source_cameras"):
            inputs["source_cameras"] = local(spec["source_cameras"])
        if spec.get("registered_cameras"):
            inputs["registered_cameras"] = local(spec["registered_cameras"])
        for key, path in inputs.items():
            if not path.is_file():
                ap.error(f"{name}: missing {key}: {path}")
        for key, expected in spec.get("sha256", {}).items():
            if key not in inputs:
                ap.error(f"{name}: unrecognized input checksum key: {key}")
            actual = digest(inputs[key])
            if actual != expected:
                ap.error(f"{name}: {key} SHA-256 mismatch: expected {expected}, got {actual}")
    if args.check_inputs:
        print(f"Checked {len(cases)} cases: files and configured SHA-256 digests match")
        return 0
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        ap.error(f"output directory must be empty: {args.out}")
    try:
        with (args.out/"suite.json").open("x") as stream:
            json.dump({"manifest": data, "phase": args.phase, "runner_args": args.runner_args}, stream, indent=2)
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
    return int(any(r.get("preflight_exit", 0) or r.get("physics_pipeline_exit", 0) for r in results))


if __name__ == "__main__":
    sys.exit(main())
