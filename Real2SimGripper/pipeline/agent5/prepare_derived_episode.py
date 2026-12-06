#!/usr/bin/env python3
"""Assemble an unregistered-source-camera adapter for a frozen or derived replay."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(root, value):
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def relative(root, path):
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("Adapter paths must remain inside the repository") from exc


def record(path, portable_path):
    return {"kind": "sha256", "sha256": sha(path), "size": path.stat().st_size,
            "path": portable_path}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output", required=True, help="New sample directory")
    parser.add_argument("--physics-dir", required=True, help="Replay directory with trace, verdict, handoff and rendered MP4s")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--variant-package", help="Derived package directory containing augmentation.json")
    mode.add_argument("--frozen-parent", action="store_true", help="Use the exact parent package recorded in the source receipt")
    parser.add_argument("--parent-package", required=True, help="Source package used to build the derived package")
    parser.add_argument("--parent-trace", required=True, help="Source episode trace used to build the derived package")
    parser.add_argument("--stage0-trace", required=True, help="Source Stage 0 trace")
    parser.add_argument("--source-video", required=True)
    parser.add_argument("--registered-cameras", help="Frozen source calibration used for this render")
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    output = resolve(root, args.output)
    physics = resolve(root, args.physics_dir)
    parent = resolve(root, args.parent_package)
    variant = parent if args.frozen_parent else resolve(root, args.variant_package)
    parent_trace = resolve(root, args.parent_trace)
    stage0 = resolve(root, args.stage0_trace)
    video = resolve(root, args.source_video)
    parent_pair = parent / "paired_targets.npz"
    pair = variant / "paired_targets.npz"
    augmentation_path = variant / "augmentation.json"
    joint_names = parent_trace.parent / "joint_names.json"
    source_compose_path = parent_trace.parent / "compose.identity.json"
    required = [parent_pair, pair, parent_trace, stage0, video,
                joint_names, source_compose_path,
                physics / "multicontact_trace.npz", physics / "verdict.json",
                physics / "pair_handoff_check.json", physics / "contact_replay_audit.json",
                physics / "camera_poses.npz", physics / "source_and_sim.mp4",
                physics / "robot_head.mp4", physics / "robot_wrist.mp4"]
    if not args.frozen_parent:
        required.append(augmentation_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing adapter inputs: " + ", ".join(missing))
    if output.exists():
        raise FileExistsError("Output must be a new path: " + str(output))
    try:
        output.relative_to(variant)
    except ValueError:
        pass
    else:
        raise ValueError("Output must not be inside the variant package being copied")

    augmentation = None if args.frozen_parent else json.loads(augmentation_path.read_text())
    source_compose = json.loads(source_compose_path.read_text())
    parent_pair_sha = sha(parent_pair)
    pair_sha = sha(pair)
    parent_trace_sha = sha(parent_trace)
    video_sha = sha(video)
    calibration = resolve(root, args.registered_cameras) if args.registered_cameras else None
    expected = {
        "parent_pair_sha256": parent_pair_sha,
        "parent_trace_sha256": parent_trace_sha,
        "source_video_sha256": video_sha,
        "pair_sha256": pair_sha,
    }
    for name, value in expected.items():
        if augmentation is not None and augmentation.get(name) != value:
            raise ValueError("augmentation.json mismatch: " + name)
    source_inputs = source_compose["inputs"]
    if args.frozen_parent:
        expected_files = {k: v["sha256"] for k, v in source_inputs["package"]["files"].items()}
        actual_files = {p.relative_to(parent).as_posix(): sha(p) for p in parent.rglob("*") if p.is_file()}
        if expected_files != actual_files:
            raise ValueError("Frozen package files differ from the original source receipt")
        if "stage0" not in source_inputs:
            raise ValueError("Frozen source receipt lacks Stage 0 identity")
    source_checks = {
        "source trace": source_inputs["trace"]["sha256"] == parent_trace_sha,
        "source pair": source_inputs["package"]["files"]["paired_targets.npz"]["sha256"] == parent_pair_sha,
        "source video": source_inputs["video"]["sha256"] == video_sha,
    }
    if "stage0" in source_inputs:
        source_checks["Stage 0 trace"] = source_inputs["stage0"]["sha256"] == sha(stage0)
    failed = [name for name, passed in source_checks.items() if not passed]
    if failed:
        raise ValueError("Source compose identity mismatch: " + ", ".join(failed))

    trace_source = physics / "multicontact_trace.npz"
    verdict_source = physics / "verdict.json"
    handoff_source = physics / "pair_handoff_check.json"
    with np.load(trace_source, allow_pickle=False) as trace:
        loaded_pair_sha = str(trace["loaded_pair_sha256"].item())
        source_frames = trace["source_frames"]
    verdict = json.loads(verdict_source.read_text())
    handoff = json.loads(handoff_source.read_text())
    if loaded_pair_sha != pair_sha or verdict.get("loaded_pair_sha256") != pair_sha or handoff.get("pair_sha256") != pair_sha:
        raise ValueError("Replay trace, verdict, handoff and derived package must share one pair SHA")
    if len(source_frames) != verdict.get("frames"):
        raise ValueError("Replay row count does not match verdict")
    with np.load(physics / "camera_poses.npz", allow_pickle=False) as cameras:
        np.testing.assert_array_equal(source_frames, cameras["source_frames"])
        if calibration:
            if sha(calibration) != source_inputs.get("registered_cameras", {}).get("sha256"):
                raise ValueError("Calibration hash differs from source receipt")
            valid = cameras["source_valid"]
            with np.load(calibration, allow_pickle=False) as reg:
                np.testing.assert_array_equal(source_frames[valid], reg["source_frames"][reg["valid"]])
                np.testing.assert_allclose(cameras["T_world_source_opencv"][valid], reg["T_world_camera"][reg["valid"]])
        elif np.any(cameras["source_valid"]):
            raise ValueError("Valid source-camera rows require --registered-cameras")

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=str(output.parent)))
    try:
        evidence = temp / "evidence"
        frozen = temp / "frozen"
        evidence.mkdir()
        frozen.mkdir()
        package_out = frozen / "package"
        shutil.copytree(variant, package_out)
        shutil.copy2(stage0, frozen / "stage0_trace.npz")
        for name in ("multicontact_trace.npz", "verdict.json", "pair_handoff_check.json", "camera_poses.npz"):
            shutil.copy2(physics / name, evidence / name)
        shutil.copy2(joint_names, evidence / "joint_names.json")
        media = ["source_and_sim.mp4", "robot_head.mp4", "robot_wrist.mp4"]
        if calibration:
            media.append("source_camera_sim.mp4")
            shutil.copy2(calibration, frozen / "registered_cameras.npz")
            shutil.copy2(physics / "source_camera_sim_frames.csv", evidence / "source_camera_sim_frames.csv")
        for name in media:
            shutil.copy2(physics / name, temp / name)
        inputs_out = temp / "inputs"
        inputs_out.mkdir()
        shutil.copy2(physics / "contact_replay_audit.json", inputs_out / "contact_replay_audit.json")
        comparison = physics.parent / "comparison.json"
        if comparison.is_file():
            shutil.copy2(comparison, inputs_out / "comparison.json")

        package_files = {}
        for path in sorted(package_out.rglob("*")):
            if path.is_file():
                package_files[path.relative_to(package_out).as_posix()] = {
                    "kind": "sha256", "sha256": sha(path), "size": path.stat().st_size}
        outputs = {}
        for name in media:
            path = temp / name
            outputs[name] = {"kind": "sha256", "sha256": sha(path), "size": path.stat().st_size}
        for name in ("camera_poses.npz", "pair_handoff_check.json"):
            path = evidence / name
            outputs[name] = {"kind": "sha256", "sha256": sha(path), "size": path.stat().st_size}
        receipt = {
            "stage": "compose", "pipeline_version": 1,
            "inputs": {
                "video": {"kind": "sha256", "sha256": video_sha, "size": video.stat().st_size,
                          "path": relative(root, video)},
                "package": {"path": "frozen/package", "files": package_files},
                "trace": record(evidence / "multicontact_trace.npz", "evidence/multicontact_trace.npz"),
                "stage0": record(frozen / "stage0_trace.npz", "frozen/stage0_trace.npz"),
                "verdict": record(evidence / "verdict.json", "evidence/verdict.json")},
            "args": {"head_camera": "zed_link", "wrist_camera": "right_realsense_link"},
            "code": {"producer": {"kind": "sha256", "sha256": sha(Path(__file__).resolve()),
                                    "size": Path(__file__).stat().st_size}},
            "outputs": outputs,
            ("derived_variant" if augmentation is not None else "frozen_replay"): {
                "source": "support-local derived package" if augmentation is not None else "verified original package",
                "source_package": relative(root, variant),
                "parent_pair_sha256": parent_pair_sha,
                "variant_pair_sha256": pair_sha,
                "loaded_pair_sha256": loaded_pair_sha,
                "parent_trace_sha256": parent_trace_sha,
                "variant_trace_sha256": sha(evidence / "multicontact_trace.npz"),
                "source_video_sha256": video_sha,
                **({k: augmentation[k] for k in ("shift_support_xy_mm", "case", "object_id", "support_id")}
                   if augmentation is not None else {"object_id": verdict["object_id"]}),
                "label": "diagnostic_candidate"},
            "note": "Fresh adapter from the selected replay trace and render; exporter consumes the selected package copied into frozen/package.",
        }
        if calibration:
            receipt["inputs"]["registered_cameras"] = source_inputs["registered_cameras"]
            csv_path = evidence / "source_camera_sim_frames.csv"
            outputs[csv_path.name] = {"kind": "sha256", "sha256": sha(csv_path), "size": csv_path.stat().st_size}
        receipt["identity"] = hashlib.sha256(
            json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        (evidence / "compose.identity.json").write_text(json.dumps(receipt, indent=2) + "\n")
        temp.replace(output)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    print(json.dumps({"output": str(output), "pair_sha256": pair_sha,
                      "trace_sha256": sha(output / "evidence/multicontact_trace.npz"),
                      "source_video_sha256": video_sha,
                      "shift_support_xy_mm": augmentation["shift_support_xy_mm"] if augmentation is not None else None,
                      "rows": len(source_frames)}))


if __name__ == "__main__":
    main()
