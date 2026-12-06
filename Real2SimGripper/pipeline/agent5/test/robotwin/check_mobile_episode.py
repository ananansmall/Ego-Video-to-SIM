#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np


def as_text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def as_strings(values):
    array = np.asarray(values)
    if array.ndim == 0:
        return np.asarray(as_text(array.item()))
    return np.asarray([as_text(value) for value in array.flat], dtype=str).reshape(array.shape)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Checks:
    def __init__(self, hdf):
        self.hdf = hdf
        self.passed = []
        self.failed = []

    def check(self, name, ok, detail=""):
        item = {"check": name}
        if detail:
            item["detail"] = detail
        (self.passed if ok else self.failed).append(item)
        return bool(ok)

    def compare(self, name, path, expected):
        if path not in self.hdf:
            return self.check(name, False, f"missing HDF dataset: {path}")
        actual = self.hdf[path][()]
        expected = np.asarray(expected)
        if actual.dtype.kind in "USO" or expected.dtype.kind in "USO":
            actual = as_strings(actual)
            expected = as_strings(expected)
        if actual.shape != expected.shape:
            return self.check(name, False, f"shape {actual.shape} != {expected.shape}")
        try:
            equal = np.array_equal(actual, expected, equal_nan=True) if actual.dtype.kind in "fc" else np.array_equal(actual, expected)
        except TypeError:
            equal = np.array_equal(actual, expected)
        return self.check(name, equal, "" if equal else "values differ")

    def attr(self, name, key, expected):
        actual = self.hdf.attrs.get(key)
        if actual is None:
            return self.check(name, False, f"missing HDF root attribute: {key}")
        ok = as_text(actual) == as_text(expected)
        return self.check(name, ok, "" if ok else f"{as_text(actual)} != {as_text(expected)}")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ranges(indices):
    values = [int(value) for value in indices]
    if not values:
        return []
    result = []
    first = previous = values[0]
    for value in values[1:]:
        if value != previous + 1:
            result.append([first, previous])
            first = value
        previous = value
    result.append([first, previous])
    return result


def placement_events(trace):
    """Attribute each opening and withdrawal to its own support visit."""
    records = []
    supports = trace["support_ids"]
    releases = trace["release_event_indices"].astype(int).tolist()
    for row, stop in zip(releases, releases[1:] + [len(supports)]):
        window = slice(row, stop)
        interrupted = np.flatnonzero((supports[window] != supports[row]) | trace["regrasp_contact"][window])
        if interrupted.size:
            stop = row + int(interrupted[0])
        opened = np.flatnonzero(trace["measured_opening"][row:stop])
        open_row = row + int(opened[0]) if opened.size else None
        clear_row = None
        if open_row is not None:
            cleared = np.flatnonzero(trace["withdrawal_clear"][open_row:stop])
            if cleared.size:
                clear_row = open_row + int(cleared[0])
        records.append(dict(authorization_row=row, support=as_text(supports[row]),
                            measured_open_row=open_row, withdrawal_clear_row=clear_row))
    return records


def main():
    parser = argparse.ArgumentParser(description="Independently validate a mobile manipulation episode HDF5.")
    parser.add_argument("episode", type=Path)
    parser.add_argument("--evidence", type=Path, help="Evidence directory (defaults to episode.parent/evidence).")
    parser.add_argument("--pair", type=Path, help="Verified source pair for older traces without a tail mask.")
    args = parser.parse_args()
    episode = args.episode.resolve()
    evidence = (args.evidence or episode.parent / "evidence").resolve()
    required = ["multicontact_trace.npz", "camera_poses.npz", "joint_names.json", "pair_handoff_check.json", "compose.identity.json"]
    missing = [name for name in required if not (evidence / name).is_file()]
    if not episode.is_file():
        missing.insert(0, str(episode))
    if missing:
        print(json.dumps({"episode": str(episode), "evidence": str(evidence), "error": "missing input files", "missing": missing}, indent=2))
        return 2

    trace_path = evidence / "multicontact_trace.npz"
    camera_path = evidence / "camera_poses.npz"
    trace = np.load(trace_path, allow_pickle=False)
    cameras = np.load(camera_path, allow_pickle=False)
    joint_names = load_json(evidence / "joint_names.json")
    pair_check = load_json(evidence / "pair_handoff_check.json")
    compose = load_json(evidence / "compose.identity.json")
    trace_sha = sha256_file(trace_path)
    pair_sha = str(pair_check.get("pair_sha256", ""))
    n = len(trace["source_frames"])
    if "terminal_hold_rows" in trace:
        terminal = np.asarray(trace["terminal_hold_rows"], dtype=bool)
    else:
        pair_path = args.pair or evidence / "paired_targets.npz"
        if not pair_path.is_file() or sha256_file(pair_path) != pair_sha:
            raise ValueError("Legacy tail verification requires the same frozen pair (--pair)")
        with np.load(pair_path, allow_pickle=False) as pair:
            np.testing.assert_array_equal(trace["source_frames"], pair["source_frames"] if "source_frames" in pair else pair["src_frames"])
        terminal = np.zeros(n, dtype=bool)
    source_video_frame = np.asarray(trace["source_frames"], dtype=np.int64).copy()
    source_video_frame[terminal] = -1

    with h5py.File(episode, "r") as hdf:
        checks = Checks(hdf)
        checks.attr("root.trace_sha256", "trace_sha256", trace_sha)
        checks.attr("root.trace_sha256_matches_compose", "trace_sha256", compose["inputs"]["trace"]["sha256"])
        checks.attr("root.pair_sha256", "pair_sha256", pair_sha)
        checks.attr("root.pair_sha256_matches_compose", "pair_sha256", compose["inputs"]["package"]["files"]["paired_targets.npz"]["sha256"])
        checks.attr("root.source_video_sha256", "source_video_sha256", compose["inputs"]["video"]["sha256"])

        timeline_expectations = {
            "timeline/replay_row": np.arange(n, dtype=np.int64),
            "timeline/execution_frame": trace["source_frames"],
            "timeline/source_video_frame": source_video_frame,
            "timeline/terminal_hold": terminal,
            "timeline/sim_time_s": trace["sim_time_s"],
            "timeline/source_time_frames": trace["source_time_frames"],
        }
        for path, expected in timeline_expectations.items():
            checks.compare(path, path, expected)
        carry_path = "timeline/carry_reference_source_frames"
        if carry_path in hdf or "validity/carry_reference" in hdf:
            carry = trace["carry_reference_source_frames"]
            lo, hi = source_video_frame[~terminal][[0, -1]]
            valid = np.isfinite(carry) & ~terminal & (carry >= lo) & (carry <= hi)
            checks.compare(carry_path, carry_path, carry)
            checks.compare("validity.carry_reference", "validity/carry_reference", valid)

        checks.compare("state.joint_names", "state/joint_names", joint_names)
        coordinated = "coordination_commands_rad" in trace
        index_key = "coordination_joint_indices" if coordinated else "arm_joint_indices"
        command_key = "coordination_commands_rad" if coordinated else "arm_joint_targets"
        for path, key in [
            ("state/q_actual", "q_actual"),
            ("state/base_world_se2", "base_world_se2"),
            ("state/right_pad_world", "actual_pad"),
            ("object/T_world_object", "actual_object"),
            ("action/base_world_se2", "base_world_se2_target"),
            ("action/issued_joint_indices", index_key),
            ("action/issued_joint_targets", command_key),
            ("action/right_fingers_m", "executed_grip"),
        ]:
            checks.compare(path, path, trace[key])

        names = [as_text(name) for name in joint_names]
        name_to_index = {name: index for index, name in enumerate(names)}
        q_actual = np.asarray(trace["q_actual"])
        for side in ("left", "right"):
            arm_indices = [name_to_index[f"{side}_arm_joint{i}"] for i in range(1, 7)]
            finger_indices = [name_to_index[f"{side}_gripper_finger_joint{i}"] for i in (1, 2)]
            checks.compare(f"state.{side}_arm_rad", f"state/{side}_arm_rad", q_actual[:, arm_indices])
            checks.compare(f"state.{side}_fingers_m", f"state/{side}_fingers_m", q_actual[:, finger_indices])

        issued_indices = np.asarray(trace[index_key], dtype=int).tolist()
        right_target_columns = [issued_indices.index(name_to_index[f"right_arm_joint{i}"]) for i in range(1, 7)]
        checks.compare("action.right_arm_rad", "action/right_arm_rad", np.asarray(trace[command_key])[:, right_target_columns])
        left_indices = [name_to_index[f"left_arm_joint{i}"] for i in range(1, 7)]
        left = np.full((n, 6), np.nan)
        for j, index in enumerate(left_indices):
            if index in issued_indices:
                left[:, j] = trace[command_key][:, issued_indices.index(index)]
        checks.compare("action.left_arm_rad", "action/left_arm_rad", left)
        checks.check("validity.left_arm_action_is_boolean", hdf["validity/left_arm_action"].dtype.kind == "b")
        checks.compare("validity.left_arm_action", "validity/left_arm_action", np.isfinite(left).all(axis=1))
        for key, dataset, flag in (("executed_grip_left", "action/left_fingers_m", "left_finger_action"),
                                   ("actual_pad_left", "state/left_pad_world", "left_pad_pose")):
            available = np.zeros(n, dtype=bool)
            if key in trace:
                checks.compare(dataset, dataset, trace[key])
                available = np.isfinite(trace[key].reshape(n, -1)).all(axis=1)
            else:
                checks.check(dataset+".unavailable", dataset not in hdf)
            checks.compare("validity."+flag, "validity/"+flag, available)

        event_map = {
            "support_ids": "support_ids",
            "authorized_release": "authorized_release",
            "measured_opening": "measured_opening",
            "withdrawal_clear": "withdrawal_clear",
            "regrasp_contact": "regrasp_contact",
            "bilateral_substeps": "bilateral_substeps",
            "support_only_substeps": "support_only_substeps",
            "held_support_impulse": "held_support_impulse",
            "measured_opening_left": "measured_opening_left",
            "authorized_release_left": "authorized_release_left",
            "bilateral_substeps_left": "bilateral_substeps_left",
            "physics_substeps": "physics_substeps",
            "release_event_indices": "release_event_indices",
            "origin_support_ids": "origin_support_ids",
            "support_collision_substeps": "support_collision_substeps",
            "self_collision_substeps": "self_collision_substeps",
            "ground_contact_substeps": "ground_contact_substeps",
            "object_clearance_mm": "object_clearance_mm",
            "base_settled": "base_settled",
            "transport_confirmed_rows": "transport_confirmed_rows",
        }
        for name, key in event_map.items():
            checks.compare(f"events.{name}", f"events/{name}", trace[key])
        checks.compare("events.support_names", "events/support_names", trace["support_names"])
        checks.compare("events.support_impulse_ns", "events/support_impulse_ns", np.asarray(trace["support_impulse_by_name"]).T)

        camera_map = {
            "T_world_head_sapien": "T_world_head_sapien",
            "T_world_wrist_sapien": "T_world_wrist_sapien",
            "T_world_source_opencv": "T_world_source_opencv",
            "T_ras_source_opencv": "T_ras_source_opencv",
            "source_valid": "source_valid",
        }
        for hdf_name, key in camera_map.items():
            checks.compare(f"vision.{hdf_name}", f"vision/{hdf_name}", cameras[key])
        source_view = "registered_cameras" in compose["inputs"]
        for name in ("source_camera_sim.mp4", "source_camera_sim_frames.csv"):
            checks.check("compose." + name, (name in compose["outputs"]) == source_view)
        if "source_camera_recorded" in hdf.attrs or not source_view:
            checks.check("vision.source_camera_recorded",
                         hdf.attrs.get("source_camera_recorded") == source_view)
        if source_view and (evidence / "source_camera_sim_frames.csv").is_file():
            with (evidence / "source_camera_sim_frames.csv").open(newline="", encoding="utf-8") as stream:
                camera_rows = list(csv.DictReader(stream))
            held_from = np.asarray([int(row["held_from_source_frame"]) for row in camera_rows], dtype=np.int64)
            checks.compare("vision.source_held_from_frame", "vision/source_held_from_frame", held_from)
        elif source_view:
            checks.check("vision.source_camera_sim_frames", False, "missing frame mapping CSV")
        else:
            checks.check("vision.unregistered_source_unobserved", not np.any(cameras["source_valid"]))
            checks.check("vision.unregistered_source_fields_absent",
                         "vision/source_K_px" not in hdf and "vision/source_held_from_frame" not in hdf)

        media_result = {}
        media = hdf.get("media")
        expected_media = {"robot_head", "robot_wrist", "source_and_sim"}
        if source_view:
            expected_media.add("source_camera_sim")
        if media is not None:
            checks.check("media.name_set", set(media.keys()) == expected_media, ", ".join(sorted(media.keys())))
        if media is None:
            checks.check("media.group", False, "missing HDF group: media")
        else:
            for name, group in media.items():
                filename = as_text(group.attrs.get("filename", ""))
                declared_sha = as_text(group.attrs.get("sha256", ""))
                declared_frames = int(group.attrs.get("frames", -1))
                row_mapping = as_text(group.attrs.get("row_mapping", ""))
                checks.check(f"media.{name}.filename", filename == f"{name}.mp4", filename)
                checks.check(f"media.{name}.row_mapping", row_mapping == "video frame i = execution row i", row_mapping)
                checks.check(f"media.{name}.frames_match_timeline", declared_frames == n, str(declared_frames))
                expected_output_sha = compose.get("outputs", {}).get(filename, {}).get("sha256")
                if expected_output_sha is not None:
                    checks.check(f"media.{name}.sha_matches_compose", declared_sha == expected_output_sha)
                else:
                    checks.check(f"media.{name}.compose_output_present", False, filename)

                embedded = None
                if "mp4_bytes" in group:
                    embedded = np.asarray(group["mp4_bytes"][()], dtype=np.uint8).tobytes()
                    embedded_sha = hashlib.sha256(embedded).hexdigest()
                    checks.check(f"media.{name}.embedded_sha256", embedded_sha == declared_sha)
                else:
                    checks.check(f"media.{name}.embedded_bytes_optional", name == "source_and_sim", "only source_and_sim may be sidecar-only")
                sidecar = episode.parent / filename
                if not sidecar.is_file():
                    checks.check(f"media.{name}.sidecar_exists", False, str(sidecar))
                    continue
                sidecar_sha = sha256_file(sidecar)
                checks.check(f"media.{name}.sidecar_sha256", sidecar_sha == declared_sha)
                if embedded is not None:
                    checks.check(f"media.{name}.sidecar_matches_embedded_bytes", sidecar.read_bytes() == embedded)
                capture = cv2.VideoCapture(str(sidecar))
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                reported_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
                pts_ms = []
                decoded_frames = 0
                while True:
                    ok, _ = capture.read()
                    if not ok:
                        break
                    pts_ms.append(capture.get(cv2.CAP_PROP_POS_MSEC))
                    decoded_frames += 1
                capture.release()
                checks.check(f"media.{name}.decoded_frames", decoded_frames == declared_frames == n, str(decoded_frames))
                checks.check(f"media.{name}.reported_frames", reported_frames == declared_frames, str(reported_frames))
                playback_fps = float(hdf.attrs["playback_fps"])
                times = np.asarray(pts_ms)
                time_error_rows = np.abs(times * playback_fps / 1000 - np.arange(decoded_frames))
                checks.check(f"media.{name}.playback_time", fps > 0 and playback_fps > 0
                             and np.all(np.diff(times) > 0) and np.all(time_error_rows < .5),
                             f"encoded FPS {fps}, reference FPS {playback_fps}")
                media_result[name] = {"filename": filename, "sha256": sidecar_sha, "frames": decoded_frames, "fps": fps, "embedded_bytes": embedded is not None}

        release_rows = [int(x) for x in np.asarray(trace["release_event_indices"]).tolist()]
        opening_rows = np.flatnonzero(trace["measured_opening"]).astype(int).tolist()
        clear_rows = np.flatnonzero(trace["withdrawal_clear"]).astype(int).tolist()
        regrasp_rows = np.flatnonzero(trace["regrasp_contact"]).astype(int).tolist()
        release_records = placement_events(trace)

    result = {
        "episode": episode.name,
        "evidence": evidence.name,
        "trace_sha256": trace_sha,
        "pair_sha256": pair_sha,
        "timeline": {
            "replay_rows": n,
            "source_video_frames": int((~terminal).sum()),
            "terminal_hold_rows": int(terminal.sum()),
            "terminal_hold_replay_range": ranges(np.flatnonzero(terminal)),
        },
        "events": {
            "placements": release_records,
            "regrasp_contact_rows": regrasp_rows,
            "measured_open_rows": opening_rows,
            "withdrawal_clear_rows": clear_rows,
        },
        "media": media_result,
        "checks_passed": len(checks.passed),
        "checks_failed": len(checks.failed),
        "failures": checks.failed,
        "status": "passed" if not checks.failed else "failed",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not checks.failed else 1


if __name__ == "__main__":
    sys.exit(main())
