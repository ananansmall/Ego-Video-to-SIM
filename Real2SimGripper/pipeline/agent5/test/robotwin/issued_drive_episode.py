#!/usr/bin/env python3
"""Package public R1 commands and independent substep replay in a portable HDF5 episode."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import h5py
import numpy as np


COMMAND_KEYS = (
    "issued_drive_targets", "issued_drive_velocity_targets", "issued_drive_stiffness",
    "issued_drive_damping", "issued_drive_force_limit", "issued_drive_source_row",
    "issued_drive_substep_in_frame", "issued_drive_time_s",
)
INITIAL_KEYS = (
    "initial_robot_qpos", "initial_robot_qvel", "initial_robot_joint_names",
    "initial_object_pose", "initial_object_linear_velocity_m_s",
    "initial_object_angular_velocity_rad_s",
)
FRAME_KEYS = (
    "source_frames", "source_time_frames", "physics_substeps", "sim_time_s", "phase_id",
    "phase_label", "q_actual", "actual_object", "object_linear_velocity_m_s",
    "object_angular_velocity_rad_s", "base_world_se2", "base_world_se2_target",
    "bilateral_substeps", "support_collision_substeps", "self_collision_substeps",
    "authorized_release", "measured_opening", "release_event_indices",
    "support_impulse_by_name", "support_names",
)
SOURCE_SUBSTEP_KEYS = (
    "issued_drive_measured_qpos", "issued_drive_measured_qvel",
    "issued_drive_measured_object_pose", "issued_drive_measured_object_linear_velocity_m_s",
    "issued_drive_measured_object_angular_velocity_rad_s", "issued_drive_support_impulse_ns",
    "issued_drive_finger_impulse_ns", "issued_drive_support_collision",
    "issued_drive_self_collision", "issued_drive_bilateral_contact",
    "issued_drive_support_names", "issued_drive_finger_names",
)
REPLAY_KEYS = (
    "source_row", "substep_in_frame", "time_s", "joint_names", "support_names", "finger_names",
    "qpos", "qvel", "object_pose", "object_linear_velocity_m_s", "object_angular_velocity_rad_s",
    "support_impulse_ns", "finger_impulse_ns", "support_collision", "self_collision",
    "bilateral_contact",
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_npz(path, keys):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in keys if key in z.files}


def normalize_commands(source):
    for key in ("issued_drive_targets", "issued_drive_velocity_targets"):
        value = source[key]
        if value.ndim == 3 and value.shape[-1] == 1:
            source[key] = value[..., 0]
    return source


def command_sha(source):
    h = hashlib.sha256()
    for key in COMMAND_KEYS:
        value = np.ascontiguousarray(source[key])
        h.update(str(value.dtype).encode())
        h.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        h.update(value.tobytes())
    return h.hexdigest()


def _write(group, name, value):
    array = np.asarray(value)
    if array.dtype.kind in "US":
        group.create_dataset(name, data=array.astype(object), dtype=h5py.string_dtype("utf-8"),
                             compression="gzip" if array.ndim and array.size > 64 else None)
    else:
        group.create_dataset(name, data=array,
                             compression="gzip" if array.ndim and array.size > 64 else None)


def _read(group, name):
    dataset = group[name]
    return dataset.asstr()[()] if dataset.dtype.kind in "OSU" else dataset[()]


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "USO" or b.dtype.kind in "USO":
        return np.array_equal(a.astype(str), b.astype(str))
    return np.array_equal(a, b, equal_nan=True)


def _json_dataset(group, name, value):
    group.create_dataset(name, data=json.dumps(value, sort_keys=True),
                         dtype=h5py.string_dtype("utf-8"))


def _task_outcome(verdict):
    for key in ("physical_pass", "pass", "task_pass"):
        if key in verdict:
            return "pass" if bool(verdict[key]) else "fail"
    rests = verdict.get("released_rest_records", [])
    if rests and any(not row.get("rested", False) for row in rests):
        return "fail"
    if rests and all(row.get("rested", False) for row in rests):
        return "pass"
    return "not_reported"


def build(package, source_trace, replay_trace, episode_hdf5):
    package, source_trace, replay_trace, episode_hdf5 = map(
        Path, (package, source_trace, replay_trace, episode_hdf5))
    if episode_hdf5.exists():
        raise FileExistsError(episode_hdf5)
    geometry_path = package / "geometry.json"
    pair_path = package / "paired_targets.npz"
    src = normalize_commands(load_npz(source_trace, COMMAND_KEYS + INITIAL_KEYS + FRAME_KEYS
                                      + SOURCE_SUBSTEP_KEYS + ("loaded_pair_sha256",
                                                               "issued_drive_geometry_sha256",
                                                               "physics_timestep_s",
                                                               "issued_drive_joint_names",
                                                               "issued_drive_modes")))
    replay = load_npz(replay_trace, REPLAY_KEYS + (
        "replay_schema_version", "source_trace_sha256", "command_sha256",
        "loaded_pair_sha256", "geometry_sha256", "initial_robot_qpos",
        "initial_robot_qvel", "initial_object_pose", "initial_object_linear_velocity_m_s",
        "initial_object_angular_velocity_rad_s", "physics_timestep_s"))
    missing = [key for key in COMMAND_KEYS + INITIAL_KEYS + ("loaded_pair_sha256", "physics_timestep_s")
               if key not in src]
    if missing:
        raise ValueError("source trace missing " + ", ".join(missing))
    missing = [key for key in REPLAY_KEYS + ("source_trace_sha256", "command_sha256",
                                               "loaded_pair_sha256", "geometry_sha256")
               if key not in replay]
    if missing:
        raise ValueError("replay trace missing " + ", ".join(missing))
    pair_sha = str(src["loaded_pair_sha256"].item())
    geometry_sha = sha256(geometry_path)
    source_geometry_sha = (str(src["issued_drive_geometry_sha256"].item())
                           if "issued_drive_geometry_sha256" in src else None)
    if sha256(pair_path) != pair_sha:
        raise ValueError("package pair does not match public-run loaded_pair_sha256")
    if source_geometry_sha is not None and source_geometry_sha != geometry_sha:
        raise ValueError("package geometry differs from captured geometry SHA")
    if str(replay["loaded_pair_sha256"].item()) != pair_sha or str(replay["geometry_sha256"].item()) != geometry_sha:
        raise ValueError("independent replay used a different pair or geometry")
    if str(replay["source_trace_sha256"].item()) != sha256(source_trace):
        raise ValueError("replay receipt does not name this public source trace")
    if str(replay["command_sha256"].item()) != command_sha(src):
        raise ValueError("replay command digest differs from captured issued drives")
    for key in ("source_row", "substep_in_frame", "time_s"):
        source_key = {"source_row": "issued_drive_source_row",
                      "substep_in_frame": "issued_drive_substep_in_frame",
                      "time_s": "issued_drive_time_s"}[key]
        if not _eq(replay[key], src[source_key]):
            raise ValueError(f"replay {key} map differs from captured commands")
    for key in INITIAL_KEYS:
        replay_key = "joint_names" if key == "initial_robot_joint_names" else key
        if replay_key not in replay or not _eq(replay[replay_key], src[key]):
            raise ValueError(f"replay initial state differs: {key}")
    receipt_path = Path(source_trace).parent / "verdict.json"
    source_verdict = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    episode_hdf5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(episode_hdf5, "w") as h:
        h.attrs["profile"] = "r1-public-issued-drive-v1"
        h.attrs["pair_sha256"] = pair_sha
        h.attrs["geometry_sha256"] = geometry_sha
        h.attrs["source_trace_sha256"] = sha256(source_trace)
        h.attrs["replay_trace_sha256"] = sha256(replay_trace)
        h.attrs["command_sha256"] = command_sha(src)
        h.attrs["physics_timestep_s"] = float(src["physics_timestep_s"])
        h.attrs["substep_count"] = len(src["issued_drive_source_row"])
        h.attrs["source_row_count"] = len(src.get("physics_substeps", []))
        h.attrs["source_task_outcome"] = _task_outcome(source_verdict)
        meta = h.create_group("metadata")
        _write(meta, "profile", "r1-public-issued-drive-v1")
        _json_dataset(meta, "source_verdict_json", source_verdict)
        meta.attrs["geometry_sha_provenance"] = (
            "source_trace" if source_geometry_sha is not None else "paired_package_hash")
        initial = h.create_group("initial")
        for key in INITIAL_KEYS:
            _write(initial, key, src[key])
        commands = h.create_group("commands")
        _write(commands, "joint_names", src["issued_drive_joint_names"])
        _write(commands, "drive_modes", src["issued_drive_modes"])
        for key in COMMAND_KEYS:
            _write(commands, key, src[key])
        source = h.create_group("source")
        frame = source.create_group("frame_measurements")
        for key in FRAME_KEYS:
            if key in src:
                _write(frame, key, src[key])
        if all(key in src for key in SOURCE_SUBSTEP_KEYS
               if key not in ("issued_drive_support_names", "issued_drive_finger_names")):
            sub = source.create_group("substep_measurements")
            for key in SOURCE_SUBSTEP_KEYS:
                if key in src:
                    _write(sub, key.removeprefix("issued_drive_"), src[key])
        replay_group = h.create_group("replay")
        replay_group.attrs["independent_scene_replay"] = True
        replay_group.attrs["route_or_release_logic_reused"] = False
        _json_dataset(replay_group, "receipt_json", json.loads(
            (Path(replay_trace).parent / "replay_receipt.json").read_text()))
        replay_initial = replay_group.create_group("initial_state")
        for key in INITIAL_KEYS:
            replay_key = "joint_names" if key == "initial_robot_joint_names" else key
            _write(replay_initial, key, replay[replay_key])
        measured = replay_group.create_group("substep_measurements")
        for key in REPLAY_KEYS:
            _write(measured, key, replay[key])
    return check(package, source_trace, replay_trace, episode_hdf5)


def attach(observation_path, drive_path, output_path):
    """Keep the validated observation schema and attach drives from the same run."""
    observation_path, drive_path, output_path = map(Path, (observation_path, drive_path, output_path))
    if output_path.exists():
        raise FileExistsError(output_path)
    with h5py.File(observation_path, "r") as observations, h5py.File(drive_path, "r") as drives:
        if observations.attrs.get("profile") != "r1-multicontact-v1" or "issued_drives" in observations:
            raise ValueError("expected a mobile observation HDF5 without an attached drive capture")
        if drives.attrs.get("profile") != "r1-public-issued-drive-v1":
            raise ValueError("expected an R1 issued-drive HDF5")
        if (observations.attrs["pair_sha256"] != drives.attrs["pair_sha256"]
                or observations.attrs["trace_sha256"] != drives.attrs["source_trace_sha256"]):
            raise ValueError("observation and issued drives must be from the same pair and physical trace")
        expected = (
            ("timeline/execution_frame", "source/frame_measurements/source_frames"),
            ("timeline/source_time_frames", "source/frame_measurements/source_time_frames"),
            ("timeline/sim_time_s", "source/frame_measurements/sim_time_s"),
            ("events/physics_substeps", "source/frame_measurements/physics_substeps"),
            ("state/joint_names", "commands/joint_names"),
            ("state/q_actual", "source/frame_measurements/q_actual"),
            ("state/base_world_se2", "source/frame_measurements/base_world_se2"),
            ("object/T_world_object", "source/frame_measurements/actual_object"),
        )
        for observed_key, drive_key in expected:
            if not _eq(_read(observations, observed_key), _read(drives, drive_key)):
                raise ValueError(f"observation and drive values differ: {observed_key}")
        digest = command_sha({key: _read(drives["commands"], key) for key in COMMAND_KEYS})
        if digest != drives.attrs["command_sha256"]:
            raise ValueError("issued drives do not match the stored command digest")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_path.parent) as temp:
            pending = Path(temp) / output_path.name
            copyfile(observation_path, pending)
            with h5py.File(pending, "r+") as merged:
                group = merged.create_group("issued_drives")
                for key, value in drives.attrs.items():
                    group.attrs[key] = value
                for key in drives:
                    drives.copy(key, group)
            output_path.hardlink_to(pending)
        return {"episode_hdf5": str(output_path), "matched_observation_fields": len(expected),
                "control_rows": int(drives.attrs["source_row_count"]),
                "drive_substeps": int(drives.attrs["substep_count"]),
                "trace_sha256": str(drives.attrs["source_trace_sha256"]),
                "command_sha256": digest}


def check(package, source_trace, replay_trace, episode_hdf5):
    package, source_trace, replay_trace, episode_hdf5 = map(
        Path, (package, source_trace, replay_trace, episode_hdf5))
    src = normalize_commands(load_npz(source_trace, COMMAND_KEYS + INITIAL_KEYS + FRAME_KEYS
                                      + SOURCE_SUBSTEP_KEYS + ("loaded_pair_sha256",
                                                               "issued_drive_geometry_sha256",
                                                               "physics_timestep_s",
                                                               "issued_drive_joint_names",
                                                               "issued_drive_modes")))
    replay = load_npz(replay_trace, REPLAY_KEYS + (
        "source_trace_sha256", "command_sha256", "loaded_pair_sha256",
        "geometry_sha256", "initial_robot_qpos", "initial_robot_qvel",
        "initial_object_pose", "initial_object_linear_velocity_m_s",
        "initial_object_angular_velocity_rad_s", "physics_timestep_s"))
    checks = {}
    with h5py.File(episode_hdf5, "r") as file:
        h = file.get("issued_drives", file)
        source_task_outcome = str(h.attrs.get("source_task_outcome", "failed_or_not_passed"))
        checks["profile"] = h.attrs.get("profile") == "r1-public-issued-drive-v1"
        checks["pair_sha256"] = h.attrs.get("pair_sha256") == str(src["loaded_pair_sha256"].item())
        checks["source_trace_sha256"] = h.attrs.get("source_trace_sha256") == sha256(source_trace)
        checks["replay_trace_sha256"] = h.attrs.get("replay_trace_sha256") == sha256(replay_trace)
        checks["command_sha256"] = h.attrs.get("command_sha256") == command_sha(src)
        for key in INITIAL_KEYS:
            checks["initial/" + key] = _eq(_read(h["initial"], key), src[key])
        for key in ("joint_names", "drive_modes"):
            src_key = "issued_drive_joint_names" if key == "joint_names" else "issued_drive_modes"
            checks["commands/" + key] = _eq(_read(h["commands"], key), src[src_key])
        for key in COMMAND_KEYS:
            checks["commands/" + key] = _eq(_read(h["commands"], key), src[key])
        for key in FRAME_KEYS:
            if key in src:
                checks["source/frame_measurements/" + key] = _eq(
                    _read(h["source/frame_measurements"], key), src[key])
        if "substep_measurements" in h["source"]:
            for key in SOURCE_SUBSTEP_KEYS:
                if key in src and key not in ("issued_drive_support_names", "issued_drive_finger_names"):
                    output_key = key.removeprefix("issued_drive_")
                    checks["source/substep_measurements/" + output_key] = _eq(
                        _read(h["source/substep_measurements"], output_key), src[key])
        for key in REPLAY_KEYS:
            checks["replay/substep_measurements/" + key] = _eq(
                _read(h["replay/substep_measurements"], key), replay[key])
        replay_initial = h["replay/initial_state"]
        for key in INITIAL_KEYS:
            replay_key = "joint_names" if key == "initial_robot_joint_names" else key
            checks["replay/initial_state/" + key] = _eq(
                _read(replay_initial, key), replay[replay_key])
        checks["same_initial_state"] = all(
            _eq(_read(h["initial"], key), _read(replay_initial, key))
            for key in ("initial_robot_qpos", "initial_robot_qvel", "initial_object_pose",
                        "initial_object_linear_velocity_m_s", "initial_object_angular_velocity_rad_s"))
        checks["same_initial_joint_order"] = _eq(
            _read(h["initial"], "initial_robot_joint_names"),
            _read(replay_initial, "initial_robot_joint_names"))
        checks["same_commands"] = str(replay["command_sha256"].item()) == command_sha(src)
    report = {
        "hdf5_readback_pass": all(checks.values()),
        "same_initial_state": checks.get("same_initial_state", False),
        "same_commands": checks.get("same_commands", False),
        "source_task_outcome": source_task_outcome,
        "checks_passed": sum(bool(value) for value in checks.values()),
        "checks_total": len(checks),
        "failed_checks": [name for name, value in checks.items() if not value],
        "episode_hdf5": str(episode_hdf5),
    }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    c = sub.add_parser("check")
    for parser in (b, c):
        parser.add_argument("package", type=Path)
        parser.add_argument("source_trace", type=Path)
        parser.add_argument("replay_trace", type=Path)
        parser.add_argument("episode_hdf5", type=Path)
    c.add_argument("report_json", type=Path)
    joined = sub.add_parser("attach")
    for key in ("observation_hdf5", "issued_drive_hdf5", "output_hdf5"):
        joined.add_argument(key, type=Path)
    args = p.parse_args()
    if args.mode == "attach":
        report = attach(args.observation_hdf5, args.issued_drive_hdf5, args.output_hdf5)
        print(json.dumps(report, indent=2))
        return
    if args.mode == "build":
        report = build(args.package, args.source_trace, args.replay_trace, args.episode_hdf5)
    else:
        report = check(args.package, args.source_trace, args.replay_trace, args.episode_hdf5)
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["hdf5_readback_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
