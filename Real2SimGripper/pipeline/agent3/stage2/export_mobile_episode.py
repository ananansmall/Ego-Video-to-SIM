"""Export one continuous R1 multicontact replay. Images use the original MP4 encoding."""
import argparse
import csv
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import h5py
import numpy as np


MEDIA = ("source_and_sim", "robot_head", "robot_wrist", "source_camera_sim")
EVENTS = (
    "support_ids", "origin_support_ids", "physics_substeps", "bilateral_substeps",
    "bilateral_substeps_left", "support_only_substeps", "held_support_impulse",
    "authorized_release", "measured_opening", "withdrawal_clear", "regrasp_contact",
    "authorized_release_left", "measured_opening_left", "transport_confirmed_rows",
    "object_clearance_mm", "base_settled", "self_collision_substeps",
    "support_collision_substeps", "ground_contact_substeps",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Source hash mismatch: {path.name}")


def write(h, path, values):
    values = np.asarray(values)
    if values.dtype.kind == "U":
        values = values.astype(h5py.string_dtype("utf-8"))
    h.create_dataset(path, data=values, compression="gzip")


def export(sample, frozen, source_video):
    evidence = sample / "evidence"
    receipt = json.loads((evidence / "compose.identity.json").read_text())
    inputs = receipt["inputs"]
    trace_path = evidence / "multicontact_trace.npz"
    pair = frozen / "package/paired_targets.npz"
    registered = frozen / "registered_cameras.npz"
    if not registered.exists():
        registered = frozen / "registered_cameras_37frames.npz"
    source_view = "registered_cameras" in inputs
    for name in ("source_camera_sim.mp4", "source_camera_sim_frames.csv"):
        if (name in receipt["outputs"]) != source_view:
            raise ValueError("Incomplete source-camera provenance in compose receipt")
    if source_view:
        verify(registered, inputs["registered_cameras"]["sha256"])
    for name, path in (("trace", trace_path), ("verdict", evidence / "verdict.json"),
                       ("video", source_video),
                       ("stage0", frozen / "stage0_trace.npz")):
        verify(path, inputs[name]["sha256"])
    pair_digest = inputs["package"]["files"]["paired_targets.npz"]["sha256"]
    verify(pair, pair_digest)
    verify(evidence / "camera_poses.npz", receipt["outputs"]["camera_poses.npz"]["sha256"])
    if source_view:
        verify(evidence / "source_camera_sim_frames.csv", receipt["outputs"]["source_camera_sim_frames.csv"]["sha256"])
    verdict = json.loads((evidence / "verdict.json").read_text())
    joint_names = json.loads((evidence / "joint_names.json").read_text())
    with TemporaryDirectory(dir=sample) as tmp, np.load(trace_path) as t, np.load(
        evidence / "camera_poses.npz"
    ) as cameras, (np.load(registered) if source_view else nullcontext()) as reg:
        frames = t["source_frames"]
        n = len(frames)
        rows = np.arange(n)
        if (n != verdict["frames"] or not np.array_equal(frames, cameras["source_frames"])
                or pair_digest != str(t["loaded_pair_sha256"]) or pair_digest != verdict["loaded_pair_sha256"]):
            raise ValueError("Trace, pair, camera or verdict identity mismatch")
        with np.load(pair) as targets:
            original = targets["source_frames"] if "source_frames" in targets else targets["src_frames"]
        if "terminal_hold_rows" in t:
            tail = t["terminal_hold_rows"]
        else:
            # Older recordings have no tail mask. Only infer zero tail from the exact frozen pair.
            np.testing.assert_array_equal(frames, original)
            tail = np.zeros(n, dtype=bool)
        if tail.dtype.kind != "b" or tail.shape != (n,):
            raise ValueError("Invalid terminal hold mask")
        np.testing.assert_array_equal(frames[~tail], original)
        if np.any(np.diff(t["sim_time_s"]) <= 0) or np.any(tail[:-1] & ~tail[1:]):
            raise ValueError("Invalid physical timeline")
        actual = t["q_actual"]
        indices = list(t["arm_joint_indices"])
        commands = t["arm_joint_targets"]
        if "coordination_commands_rad" in t:
            full_indices = list(t["coordination_joint_indices"])
            full_commands = t["coordination_commands_rad"]
            np.testing.assert_array_equal(full_commands[:, [full_indices.index(i) for i in indices]], commands)
            indices, commands = full_indices, full_commands
        if (any(i < 0 or i >= len(joint_names) for i in indices)
                or commands.shape != (n, len(indices))):
            raise ValueError("Invalid issued joint columns")
        if len(joint_names) != actual.shape[1] or len(set(joint_names)) != len(joint_names):
            raise ValueError("Invalid active joint inventory")
        expected_issued = [f"right_arm_joint{i}" for i in range(1, 7)] + [
            f"torso_joint{i}" for i in range(1, 5)]
        bimanual_issued = expected_issued + [f"left_arm_joint{i}" for i in range(1, 7)]
        if [joint_names[i] for i in indices] not in (expected_issued, bimanual_issued):
            raise ValueError("Issued joint names do not match the recorded R1 execution profile")
        destination = sample / "episode.hdf5"
        partial = Path(tmp) / destination.name
        with h5py.File(partial, "w") as h:
            h.attrs.update(episode_id=sample.name+"-"+inputs["trace"]["sha256"][:12],
                           profile="r1-multicontact-v1", trace_sha256=inputs["trace"]["sha256"],
                           pair_sha256=pair_digest, source_video_sha256=inputs["video"]["sha256"],
                           object_id=verdict["object_id"], training_status="not_assessed_by_exporter",
                           source_fps=t["source_fps"].item(), playback_fps=t["playback_fps"].item())
            write(h, "timeline/replay_row", rows)
            write(h, "timeline/execution_frame", frames)
            write(h, "timeline/source_video_frame", np.where(tail, -1, frames))
            write(h, "timeline/terminal_hold", tail)
            for key in ("source_time_frames", "sim_time_s"):
                write(h, "timeline/"+key, t[key])
            if "carry_reference_source_frames" in t:
                carry = t["carry_reference_source_frames"]
                if carry.shape != (n,):
                    raise ValueError("Carry progress clock must match the physical execution rows")
                carry_valid = np.isfinite(carry) & ~tail & (carry >= original[0]) & (carry <= original[-1])
                write(h, "timeline/carry_reference_source_frames", carry)
                write(h, "validity/carry_reference", carry_valid)
                if "live_carry_object_to_pad" in t:
                    anchor = t["live_carry_object_to_pad"]
                    anchored = t["live_carry_anchor_rows"]
                    if (anchor.shape != (n, 4, 4) or anchored.shape != (n,)
                            or not np.isfinite(anchor[anchored]).all()):
                        raise ValueError("Invalid measured object-to-pad transform")
                    write(h, "reference/carry_object_to_pad", anchor)
                    h["reference/carry_object_to_pad"].attrs.update(units="m", coordinate_frame="object")
                    write(h, "validity/carry_anchor", anchored)
                if "carry_feedback_extra_substeps" in t:
                    extra = t["carry_feedback_extra_substeps"]
                    if extra.shape != (n,) or np.any(extra < 0):
                        raise ValueError("Invalid number of carry tracking substeps")
                    write(h, "events/carry_feedback_extra_substeps", extra)
            if "release_source_rows" in t:
                release_row = t["release_source_rows"]
                reached = t["release_source_reached"]
                valid = release_row >= 0
                if (release_row.shape != (n,) or release_row.dtype.kind != "i"
                        or reached.shape != (n,) or reached.dtype.kind != "b"
                        or np.any(release_row < -1) or np.any(release_row[valid] >= len(original))
                        or np.any(valid & ~tail) or np.any(reached & ~valid)
                        or np.any(np.diff(release_row[valid]) < 0)
                        or np.any(np.diff(release_row[valid]) > 1)):
                    raise ValueError("Invalid ordered release reference timeline")
                write(h, "timeline/release_reference_pair_row", release_row)
                write(h, "events/release_reference_reached", reached)
                lift = t.get("release_source_support_lift_m", np.zeros(n))
                if lift.shape != (n,) or not np.isfinite(lift).all() or np.any(lift < 0):
                    raise ValueError("Invalid collision clearance lift on release timeline")
                write(h, "reference/release_support_lift_m", lift)
                h["reference/release_support_lift_m"].attrs["units"] = "m"
            for name, key in (("source_right_pad_world", "source_pad"),
                              ("task_right_pad_world", "right_task_pad"),
                              ("issued_fk_right_pad_world", "command_pad_fk")):
                if key in t:
                    write(h, "reference/"+name, t[key])
                    h["reference/"+name].attrs.update(units="m", coordinate_frame="world")
            write(h, "state/joint_names", joint_names)
            write(h, "state/q_actual", actual)
            write(h, "action/issued_joint_indices", indices)
            write(h, "action/issued_joint_targets", commands)
            for side in ("right", "left"):
                joints = [joint_names.index(f"{side}_arm_joint{i}") for i in range(1, 7)]
                fingers = [joint_names.index(f"{side}_gripper_finger_joint{i}") for i in (1, 2)]
                write(h, f"state/{side}_arm_rad", actual[:, joints])
                write(h, f"state/{side}_fingers_m", actual[:, fingers])
                target = np.full((n, 6), np.nan)
                for col, joint in enumerate(joints):
                    if joint in indices:
                        target[:, col] = commands[:, indices.index(joint)]
                write(h, f"action/{side}_arm_rad", target)
                write(h, f"validity/{side}_arm_action", np.isfinite(target).all(axis=1))
            for name, key in (("action/right_fingers_m", "executed_grip"),
                              ("state/base_world_se2", "base_world_se2"),
                              ("action/base_world_se2", "base_world_se2_target"),
                              ("state/right_pad_world", "actual_pad"),
                              ("object/T_world_object", "actual_object")):
                write(h, name, t[key])
            for trace_key, dataset, flag, shape in (
                ("executed_grip_left", "action/left_fingers_m", "left_finger_action", (n, 2)),
                ("actual_pad_left", "state/left_pad_world", "left_pad_pose", (n, 4, 4)),
            ):
                available = np.zeros(n, dtype=bool)
                if trace_key in t:
                    values = t[trace_key]
                    if values.shape != shape:
                        raise ValueError(f"{trace_key}: expected {shape}, got {values.shape}")
                    channel_rows = values.reshape(n, -1)
                    available = np.isfinite(channel_rows).all(axis=1)
                    if not np.all(available | np.isnan(channel_rows).all(axis=1)):
                        raise ValueError(f"{trace_key}: partially recorded or infinite row")
                    write(h, dataset, values)
                write(h, "validity/"+flag, available)
            for key in EVENTS:
                if len(t[key]) != n:
                    raise ValueError(f"Event length mismatch: {key}")
                write(h, "events/"+key, t[key])
            support_overrides = verdict.get("effective_support_overrides", {})
            if support_overrides:
                effective = t["support_ids"].copy()
                names = set(t["support_names"].tolist())
                for row, support in support_overrides.items():
                    row = int(row)
                    if not 0 <= row < n or support not in names:
                        raise ValueError("Invalid runtime support in the verified verdict")
                    effective[row] = support
                write(h, "events/effective_support_ids", effective)
            write(h, "events/support_names", t["support_names"])
            write(h, "events/support_impulse_ns", t["support_impulse_by_name"].T)
            write(h, "events/release_event_indices", t["release_event_indices"])
            h["events/support_impulse_ns"].attrs["units"] = "N*s"
            h["events/held_support_impulse"].attrs["units"] = "N*s"
            h["state/base_world_se2"].attrs["units"] = "m,m,rad"
            h["action/base_world_se2"].attrs["units"] = "m,m,rad"
            for key in cameras.files:
                if key != "source_frames":
                    write(h, "vision/"+key, cameras[key])
            valid = cameras["source_valid"]
            if not source_view and np.any(valid):
                raise ValueError("Valid source-camera poses require registered calibration")
            h.attrs["source_camera_recorded"] = source_view
            if source_view:
                np.testing.assert_array_equal(frames[valid], reg["source_frames"][reg["valid"]])
                np.testing.assert_allclose(cameras["T_world_source_opencv"][valid],
                                           reg["T_world_camera"][reg["valid"]])
                K = [[reg["fx"].item(), 0, reg["cx"].item()],
                     [0, reg["fy"].item(), reg["cy"].item()], [0, 0, 1]]
                write(h, "vision/source_K_px", K)
                with (evidence / "source_camera_sim_frames.csv").open() as fp:
                    mapping = list(csv.DictReader(fp))
                np.testing.assert_array_equal([int(r["sim_video_frame"]) for r in mapping], rows)
                np.testing.assert_array_equal([int(r["source_frame"]) for r in mapping], frames)
                np.testing.assert_array_equal([int(r["registered_view"]) for r in mapping], valid)
                write(h, "vision/source_held_from_frame", [int(r["held_from_source_frame"]) for r in mapping])
            for name in MEDIA:
                if name == "source_camera_sim" and not source_view:
                    continue
                video = sample / (name+".mp4")
                digest = receipt["outputs"][video.name]["sha256"]
                verify(video, digest)
                stream = cv2.VideoCapture(str(video))
                try:
                    rate = float(t["playback_fps"])
                    media_rate = stream.get(cv2.CAP_PROP_FPS)
                    pts_ms = []
                    while stream.grab():
                        pts_ms.append(stream.get(cv2.CAP_PROP_POS_MSEC))
                    timestamps = np.asarray(pts_ms)
                    if (rate <= 0 or media_rate <= 0 or len(pts_ms) != n
                            or not np.all(np.diff(timestamps) > 0)
                            or not np.all(np.abs(timestamps * rate / 1000 - rows) < 0.5)):
                        raise ValueError(f"Video time axis mismatch: {video.name}")
                finally:
                    stream.release()
                group = h.create_group("media/"+name)
                group.attrs.update(filename=video.name, sha256=digest, frames=n, encoded_fps=media_rate,
                                   row_mapping="video frame i = execution row i")
                if name != "source_and_sim":
                    group.create_dataset("mp4_bytes", data=np.frombuffer(video.read_bytes(), dtype=np.uint8))
        partial.replace(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="MP4 directory with an evidence/ subdirectory")
    parser.add_argument("frozen", type=Path, help="Frozen sample directory with the matching Stage 0 trace and pair")
    parser.add_argument("source_video", type=Path)
    args = parser.parse_args()
    print(export(args.sample, args.frozen, args.source_video))
