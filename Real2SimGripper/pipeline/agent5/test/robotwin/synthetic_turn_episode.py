#!/usr/bin/env python3
"""Package and read back a synthetic R1 turn trace without a source-video claim."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from pipeline.shared.episode_hdf5 import encode_jpg

CONTACT_COLUMNS = (
    "sim_time_s", "bilateral_steps", "rear_only_steps", "left_pad_Ns",
    "right_pad_Ns", "front_support_Ns", "rear_support_Ns",
    "robot_support_collision_steps",
)
CSV_CONTACT_COLUMNS = (
    "sim_s", "bilateral_steps", "rear_only_steps", "left_pad_Ns",
    "right_pad_Ns", "front_Ns", "rear_Ns", "robot_support_collision_steps",
)
CAMERA_FILES = {"head": "head.mp4", "right_wrist": "right_wrist.mp4", "overview": "overview.mp4"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scalar(value):
    item = np.asarray(value).item()
    return item.decode("utf-8") if isinstance(item, bytes) else str(item)


def strings(values):
    return np.asarray([scalar(value) for value in np.asarray(values).reshape(-1)], dtype=str)


def load_run(run_dir, geometry_path, hand_path):
    run_dir, geometry_path, hand_path = map(Path, (run_dir, geometry_path, hand_path))
    trace_path, result_path, frames_path = (run_dir / name for name in ("trace.npz", "result.json", "frames.csv"))
    for path in (trace_path, result_path, frames_path, geometry_path, hand_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    trace_sha, geometry_sha, hand_sha = (sha256(path) for path in (trace_path, geometry_path, hand_path))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    trace_file = np.load(trace_path, allow_pickle=False)
    trace = {name: trace_file[name] for name in trace_file.files}
    if scalar(trace["geometry_sha256"]) != geometry_sha or result.get("geometry_sha256") != geometry_sha:
        raise ValueError("geometry identity mismatch")
    if scalar(trace["hand_sha256"]) != hand_sha or result.get("hand_sha256") != hand_sha:
        raise ValueError("hand target identity mismatch")
    names = strings(trace["joint_names"]).tolist()
    n, width = trace["q_actual"].shape
    required = ("source_row", "actions", "q_actual", "qvel", "T_world_object",
                "T_world_pad", "T_world_left_pad", "initial_q", "initial_object",
                "timing_and_contact", "T_world_camera", "camera_K", "camera_wh", "cameras", "phase")
    missing = [key for key in required if key not in trace]
    if missing:
        raise ValueError(f"trace is missing fields: {missing}")
    if not n or len(names) != width or len(set(names)) != width:
        raise ValueError("invalid state rows or joint names")
    for key in ("actions", "qvel"):
        if trace[key].shape != (n, width) or not np.isfinite(trace[key]).all():
            raise ValueError(f"invalid trace array: {key}")
    for key in ("T_world_object", "T_world_pad", "T_world_left_pad"):
        if trace[key].shape != (n, 4, 4) or not np.isfinite(trace[key]).all():
            raise ValueError(f"invalid pose array: {key}")
    if trace["initial_q"].shape != (width,) or trace["initial_object"].shape != (4, 4):
        raise ValueError("invalid initial state")
    contacts = np.asarray(trace["timing_and_contact"], float)
    if contacts.shape != (n, len(CONTACT_COLUMNS)) or not np.isfinite(contacts).all():
        raise ValueError("invalid timing/contact trace")
    cameras = strings(trace["cameras"]).tolist()
    if len(cameras) != len(set(cameras)) or any(name not in CAMERA_FILES for name in cameras):
        raise ValueError(f"unsupported camera names: {cameras}")
    nc = len(cameras)
    if trace["T_world_camera"].shape != (n, nc, 4, 4):
        raise ValueError("camera pose rows do not align with robot state")
    if trace["camera_K"].shape != (nc, 3, 3) or trace["camera_wh"].shape != (nc, 2):
        raise ValueError("invalid camera calibration arrays")
    if strings(trace["phase"]).shape != (n,) or trace["source_row"].shape != (n,):
        raise ValueError("timeline fields do not align with state rows")
    if not np.isfinite(trace["T_world_camera"]).all() or not np.isfinite(trace["camera_K"]).all():
        raise ValueError("non-finite camera state")
    for camera in cameras:
        if not (run_dir / CAMERA_FILES[camera]).is_file():
            raise FileNotFoundError(run_dir / CAMERA_FILES[camera])
    with Path(geometry_path).open(encoding="utf-8") as stream:
        geometry = json.load(stream)
    for support in (result.get("initial_support"), result.get("final_support")):
        if support not in geometry.get("supports", {}):
            raise ValueError(f"unknown support in result: {support}")
    _check_frames_csv(frames_path, trace)
    return dict(run_dir=run_dir, geometry_path=geometry_path, hand_path=hand_path,
                trace_path=trace_path, result_path=result_path, trace=trace, result=result,
                geometry=geometry, trace_sha=trace_sha, result_sha=sha256(result_path),
                geometry_sha=geometry_sha, hand_sha=hand_sha)


def _check_frames_csv(path, trace):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    n = len(trace["source_row"])
    if len(rows) != n:
        raise ValueError(f"frames.csv has {len(rows)} rows, trace has {n}")
    contacts = np.asarray(trace["timing_and_contact"], float)
    phases = strings(trace["phase"])
    for i, row in enumerate(rows):
        if int(row["source_row"]) != int(trace["source_row"][i]) or row["phase"] != phases[i]:
            raise ValueError(f"frames.csv timeline mismatch at replay row {i}")
        actual = np.array([float(row[name]) for name in CSV_CONTACT_COLUMNS])
        if not np.allclose(actual, contacts[i], atol=1e-9, rtol=0):
            raise ValueError(f"frames.csv contact mismatch at replay row {i}")


def _support_contains(point, support):
    center = np.asarray(support["center"], float)[:2]
    half = np.asarray(support["half_extents"], float)[:2]
    yaw = float(support.get("yaw", 0.))
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[c, s], [-s, c]]) @ (np.asarray(point, float)[:2] - center)
    return bool(np.all(np.abs(local) <= half + 1e-6))


def transport_summary(trace, result, geometry):
    supports = geometry["supports"]
    first, last = result["initial_support"], result["final_support"]
    start = np.asarray(trace["initial_object"], float)[:3, 3]
    poses = np.asarray(trace["T_world_object"], float)
    end = poses[-1, :3, 3]
    center_distance = float(np.linalg.norm(np.asarray(supports[last]["center"])[:2]
                                           - np.asarray(supports[first]["center"])[:2]))
    xy_delta = float(np.linalg.norm(end[:2] - start[:2]))
    lift_mm = float((poses[:, 2, 3].max() - start[2]) * 1000)
    contacts = np.asarray(trace["timing_and_contact"], float)
    bilateral_rows = int(np.count_nonzero(contacts[:, 1] > 0))
    rear_contact_rows = int(np.count_nonzero(contacts[:, 6] > 0))
    first_hit = _support_contains(start, supports[first])
    last_hit = _support_contains(end, supports[last])
    crosses_supports = (first != last and first_hit and last_hit and center_distance > 1e-6
                        and xy_delta >= center_distance * .5)
    transported = bool(crosses_supports and lift_mm >= 50. and bilateral_rows and rear_contact_rows)
    return dict(initial_support=first, final_support=last, initial_object_in_support=first_hit,
                final_object_in_support=last_hit, support_center_separation_m=center_distance,
                object_xy_travel_m=xy_delta, max_lift_mm=lift_mm,
                bilateral_contact_rows=bilateral_rows, rear_support_contact_rows=rear_contact_rows,
                transport_observed=transported)


def _video_frames(path, count, wh):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open camera video: {path}")
    width, height = map(int, wh)
    frames = []
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            if bgr.shape[:2] != (height, width):
                raise ValueError(f"video frame size differs from camera_wh: {path}")
            frames.append(encode_jpg(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    if len(frames) != count:
        raise ValueError(f"{path.name} decoded {len(frames)} frames; trace has {count}")
    return frames


def _put(hdf, path, data, dtype=None):
    group, name = path.rsplit("/", 1)
    hdf.require_group(group).create_dataset(name, data=data, dtype=dtype)


def build(run_dir, geometry_path, hand_path, output):
    source = load_run(run_dir, geometry_path, hand_path)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    trace, result = source["trace"], source["result"]
    n = len(trace["source_row"])
    cameras = strings(trace["cameras"]).tolist()
    frames = {name: _video_frames(source["run_dir"] / CAMERA_FILES[name], n,
                                  trace["camera_wh"][i]) for i, name in enumerate(cameras)}
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    os.close(fd)
    try:
        with h5py.File(temp_name, "w") as hdf:
            hdf.attrs.update(profile="synthetic-turn-r1-v1", source_kind="synthetic",
                             robot="Galaxea_R1", trace_sha256=source["trace_sha"],
                             geometry_sha256=source["geometry_sha"], hand_sha256=source["hand_sha"],
                             result_sha256=source["result_sha"],
                             physical_pass=bool(result.get("physical_pass", False)),
                             diagnostic_only=True)
            hdf.create_dataset("data_format_version", data="synthetic-turn-r1-v1")
            text = h5py.string_dtype("utf-8")
            string_array = lambda values: np.asarray(values, dtype=object)
            q = np.asarray(trace["q_actual"])
            names = strings(trace["joint_names"]).tolist()
            base = np.column_stack([q[:, names.index(name)] for name in
                                    ("planar_joint_x", "planar_joint_y", "planar_joint_yaw")])
            contacts = np.asarray(trace["timing_and_contact"], float)
            substeps = int(np.asarray(trace["substeps"]).item())
            dt = float(result.get("physics_dt_s", .004))
            sim_times = contacts[:, 0]
            frequency = int(round(1. / np.median(np.diff(sim_times)))) if len(sim_times) > 1 else 1
            datasets = {
                "timeline/replay_row": np.arange(n, dtype=np.int64),
                "timeline/execution_frame": np.arange(n, dtype=np.int64),
                "timeline/source_row": trace["source_row"],
                "timeline/sim_time_s": sim_times,
                "timeline/phase": string_array(strings(trace["phase"])),
                "state/joint_names": string_array(names),
                "state/q_actual": q,
                "state/qvel": trace["qvel"],
                "state/base_world_se2": base,
                "state/right_pad_world": trace["T_world_pad"],
                "state/left_pad_world": trace["T_world_left_pad"],
                "state/initial_q": trace["initial_q"],
                "action/joint_targets": trace["actions"],
                "action/source_row": trace["source_row"],
                "object/T_world_object": trace["T_world_object"],
                "object/T_initial_object": trace["initial_object"],
                "physics/timing_and_contact": contacts,
                "physics/contact_columns": string_array(CONTACT_COLUMNS),
                "physics/substeps_per_row": np.full(n, substeps, dtype=np.int32),
                "physics/dt_s": np.full(n, dt, dtype=np.float64),
                "events/physical_pass": np.bool_(result.get("physical_pass", False)),
                "events/measured_open": np.bool_(result.get("measured_open", False)),
                "events/phase_events_json": json.dumps(result.get("phase_events", {}), sort_keys=True),
                "events/result_json": json.dumps(result, sort_keys=True),
                "provenance/input_paths_json": json.dumps({
                    "run_dir": str(source["run_dir"]), "geometry": str(source["geometry_path"]),
                    "hand_targets": str(source["hand_path"]), "trace": str(source["trace_path"]),
                    "result": str(source["result_path"])}, sort_keys=True),
                "provenance/transport_json": json.dumps(transport_summary(trace, result, source["geometry"]),
                                                       sort_keys=True),
            }
            string_paths = {"timeline/phase", "state/joint_names", "physics/contact_columns",
                            "events/phase_events_json", "events/result_json",
                            "provenance/input_paths_json", "provenance/transport_json"}
            for path, data in datasets.items():
                _put(hdf, path, data, dtype=text if path in string_paths else None)
            _put(hdf, "additional_info/frequency", np.int32(frequency))
            _put(hdf, "additional_info/instructions", str(result.get("profile", "synthetic R1 turn")), dtype=text)
            _put(hdf, "vision/camera_names", string_array(cameras), dtype=text)
            camera_poses = np.asarray(trace["T_world_camera"])
            camera_k = np.asarray(trace["camera_K"])
            camera_wh = np.asarray(trace["camera_wh"])
            for i, name in enumerate(cameras):
                group = hdf.require_group(f"vision/{name}")
                group.create_dataset("T_world_camera", data=camera_poses[:, i])
                group.create_dataset("intrinsic_matrix",
                                     data=np.broadcast_to(camera_k[i], (n, 3, 3)).copy())
                group.create_dataset("extrinsics_matrix", data=camera_poses[:, i, :3, :4])
                group.create_dataset("camera_wh", data=np.broadcast_to(camera_wh[i], (n, 2)).copy())
                width, height = map(int, camera_wh[i])
                group.create_dataset("shape", data=np.array([height, width, 3], dtype=np.int32))
                colors = group.create_dataset("colors", shape=(n,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
                for row, jpeg in enumerate(frames[name]):
                    colors[row] = np.frombuffer(jpeg, dtype=np.uint8)
            cam_index = {name: i for i, name in enumerate(cameras)}
            for name, standard in (("head", "head"), ("right_wrist", "wrist")):
                if name in cam_index:
                    _put(hdf, f"vision/T_world_{standard}_sapien", camera_poses[:, cam_index[name]])
        os.replace(temp_name, output)
    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return dict(episode=str(output), rows=n, cameras=cameras, trace_sha256=source["trace_sha"],
                geometry_sha256=source["geometry_sha"], hand_sha256=source["hand_sha"],
                physical_pass=bool(result.get("physical_pass", False)))


def _camera_span(poses):
    pos = np.asarray(poses)[:, :3, 3]
    if len(pos) < 2:
        return dict(rows=len(pos), max_step_mm=0., path_length_mm=0., span_mm=0.)
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1) * 1000.
    return dict(rows=len(pos), max_step_mm=float(steps.max(initial=0.)),
                path_length_mm=float(steps.sum()),
                span_mm=float(np.linalg.norm(pos[-1] - pos[0]) * 1000.))


def check(run_dir, geometry_path, hand_path, episode, report_path):
    source = load_run(run_dir, geometry_path, hand_path)
    trace, result = source["trace"], source["result"]
    n = len(trace["source_row"])
    cameras = strings(trace["cameras"]).tolist()
    with h5py.File(episode, "r") as hdf:
        expected_attrs = {"profile": "synthetic-turn-r1-v1", "trace_sha256": source["trace_sha"],
                          "geometry_sha256": source["geometry_sha"], "hand_sha256": source["hand_sha"],
                          "result_sha256": source["result_sha"]}
        for key, expected in expected_attrs.items():
            actual = hdf.attrs.get(key)
            if actual is None or scalar(actual) != expected:
                raise ValueError(f"HDF5 provenance mismatch: {key}")
        if bool(hdf.attrs["physical_pass"]) != bool(result.get("physical_pass", False)):
            raise ValueError("HDF5 physical verdict differs from result.json")
        for path, expected in (
            ("timeline/replay_row", np.arange(n, dtype=np.int64)),
            ("timeline/execution_frame", np.arange(n, dtype=np.int64)),
            ("timeline/source_row", trace["source_row"]),
            ("timeline/sim_time_s", trace["timing_and_contact"][:, 0]),
            ("timeline/phase", strings(trace["phase"])),
            ("state/joint_names", strings(trace["joint_names"])),
            ("state/q_actual", trace["q_actual"]), ("state/qvel", trace["qvel"]),
            ("state/right_pad_world", trace["T_world_pad"]),
            ("state/left_pad_world", trace["T_world_left_pad"]),
            ("state/initial_q", trace["initial_q"]),
            ("action/joint_targets", trace["actions"]),
            ("action/source_row", trace["source_row"]),
            ("object/T_world_object", trace["T_world_object"]),
            ("object/T_initial_object", trace["initial_object"]),
            ("physics/timing_and_contact", trace["timing_and_contact"]),
        ):
            actual = hdf[path].asstr()[:] if hdf[path].dtype.kind in "OSU" else hdf[path][:]
            if not np.array_equal(actual, expected):
                raise ValueError(f"HDF5 readback differs from trace: {path}")
        camera_poses = np.asarray(trace["T_world_camera"])
        camera_k, camera_wh = np.asarray(trace["camera_K"]), np.asarray(trace["camera_wh"])
        camera_stats = {}
        for i, name in enumerate(cameras):
            group = hdf[f"vision/{name}"]
            if group["colors"].shape != (n,):
                raise ValueError(f"camera frame count differs: {name}")
            if not np.array_equal(group["T_world_camera"][:], camera_poses[:, i]):
                raise ValueError(f"camera poses differ: {name}")
            if not np.array_equal(group["intrinsic_matrix"][:],
                                  np.broadcast_to(camera_k[i], (n, 3, 3))):
                raise ValueError(f"camera intrinsics differ: {name}")
            if not np.array_equal(group["camera_wh"][:],
                                  np.broadcast_to(camera_wh[i], (n, 2))):
                raise ValueError(f"camera size differs: {name}")
            width, height = map(int, camera_wh[i])
            for row in range(n):
                image = cv2.imdecode(np.asarray(group["colors"][row], np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape != (height, width, 3):
                    raise ValueError(f"camera image failed decode at replay row {row}: {name}")
            camera_stats[name] = _camera_span(camera_poses[:, i])
        transport = transport_summary(trace, result, source["geometry"])
    report = dict(profile="synthetic-turn-r1-v1", rows=n, cameras=camera_stats,
                  physical_pass=bool(result.get("physical_pass", False)),
                  transport=transport, readback_pass=True,
                  trace_sha256=source["trace_sha"], geometry_sha256=source["geometry_sha"],
                  hand_sha256=source["hand_sha"], source_video="not applicable: synthetic input")
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser, check_parser = sub.add_parser("build"), sub.add_parser("check")
    for command_parser in (build_parser, check_parser):
        command_parser.add_argument("run_dir", type=Path)
        command_parser.add_argument("geometry_json", type=Path)
        command_parser.add_argument("hand_npz", type=Path)
    build_parser.add_argument("episode_hdf5", type=Path)
    check_parser.add_argument("episode_hdf5", type=Path)
    check_parser.add_argument("report_json", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        result = build(args.run_dir, args.geometry_json, args.hand_npz, args.episode_hdf5)
    else:
        result = check(args.run_dir, args.geometry_json, args.hand_npz,
                       args.episode_hdf5, args.report_json)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
