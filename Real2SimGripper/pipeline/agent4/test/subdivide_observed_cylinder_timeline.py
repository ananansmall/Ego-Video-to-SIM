#!/usr/bin/env python3
"""Expand a paired hand/object timeline while retaining its original source clock."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rotation_midpoint(a, b):
    relative = a.T @ b
    if (not np.allclose(a.T @ a, np.eye(3), atol=1e-3)
            or not np.allclose(b.T @ b, np.eye(3), atol=1e-3)
            or np.linalg.det(a) <= 0 or np.linalg.det(b) <= 0):
        raise ValueError("pose rotation is not in SO(3)")
    vector, _ = cv2.Rodrigues(relative)
    return a @ cv2.Rodrigues(vector * 0.5)[0]


def pose_midpoint(a, b, valid=True):
    result = np.full((4, 4), np.nan, dtype=float)
    if not valid or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return result
    result[:3, :3] = rotation_midpoint(a[:3, :3], b[:3, :3])
    result[:3, 3] = (a[:3, 3] + b[:3, 3]) * 0.5
    result[3] = (0., 0., 0., 1.)
    return result


def associated_validity(key, data, left_valid, right_valid):
    lower = key.lower()
    if lower.startswith("j_left") and "visible_left" in data:
        return np.asarray(data["visible_left"], dtype=bool)
    if lower.startswith("j_right") and "visible_right" in data:
        return np.asarray(data["visible_right"], dtype=bool)
    if "left" in lower:
        return left_valid
    if "right" in lower or key == "T_world_pad":
        return right_valid
    return None


def expand_array(key, value, n, data, left_valid, right_valid):
    a = np.asarray(value)
    if a.ndim == 0 or a.shape[0] != n:
        return a.copy()
    dense = np.empty((2 * n - 1, *a.shape[1:]), dtype=a.dtype)
    dense[::2] = a
    lower, upper = a[:-1], a[1:]
    valid = associated_validity(key, data, left_valid, right_valid)
    if a.ndim == 3 and a.shape[1:] == (4, 4):
        for i in range(n - 1):
            dense[2 * i + 1] = pose_midpoint(
                lower[i], upper[i], True if valid is None else valid[i] and valid[i + 1])
    elif a.ndim == 3 and a.shape[1:] == (3, 3):
        for i in range(n - 1):
            if valid is not None and not (valid[i] and valid[i + 1]):
                dense[2 * i + 1] = np.nan
            elif np.isfinite(lower[i]).all() and np.isfinite(upper[i]).all():
                dense[2 * i + 1] = rotation_midpoint(lower[i], upper[i])
            else:
                dense[2 * i + 1] = np.nan
    elif key in ("base_reference_se2", "base_se2"):
        dense[1::2, :2] = (lower[:, :2] + upper[:, :2]) * 0.5
        yaw_delta = np.arctan2(np.sin(upper[:, 2] - lower[:, 2]),
                               np.cos(upper[:, 2] - lower[:, 2]))
        dense[1::2, 2] = lower[:, 2] + yaw_delta * 0.5
    elif "observed" in key or key.startswith("visible_"):
        dense[1::2] = False
    elif key in ("hand_filled", "object_filled", "hand_filled_left"):
        dense[1::2] = True
        if key == "hand_filled_left":
            dense[1::2] = left_valid[:-1] & left_valid[1:]
    elif key == "hand_missing_left":
        dense[1::2] = ~(left_valid[:-1] & left_valid[1:])
    elif key.endswith("_valid") or key.endswith("_mask"):
        dense[1::2] = lower.astype(bool) & upper.astype(bool)
    elif key.endswith("_missing") or key.endswith("_unavailable"):
        dense[1::2] = lower.astype(bool) | upper.astype(bool)
    elif key.endswith("_visible"):
        dense[1::2] = lower.astype(bool) & upper.astype(bool)
    elif a.dtype.kind in "fc":
        midpoint = (lower + upper) * 0.5
        if valid is not None:
            midpoint[~(valid[:-1] & valid[1:])] = np.nan
        dense[1::2] = midpoint
    else:
        dense[1::2] = lower
    return dense


def expand_archive(data, frames, fps):
    n = len(frames)
    if n < 2 or not np.array_equal(np.diff(frames), np.ones(n - 1, dtype=int)):
        raise ValueError("input source frames must be contiguous integers")
    if "src_frames" in data:
        key = "src_frames"
    elif "source_frames" in data:
        key = "source_frames"
    else:
        raise ValueError("timeline archive has no source frame axis")
    if not np.array_equal(data[key], frames):
        raise ValueError("archive is not on the paired source-frame axis")
    left_pose = data.get("T_world_pad_left")
    left_finite = (np.isfinite(left_pose).all(axis=(1, 2))
                   if left_pose is not None else np.zeros(n, dtype=bool))
    left_valid = np.asarray(data.get("left_pad_valid", left_finite), dtype=bool)
    if left_valid.shape != (n,) or (left_pose is not None and np.any(left_valid & ~left_finite)):
        raise ValueError("left_pad_valid conflicts with finite left poses")
    right_pose = data.get("T_world_pad")
    right_finite = (np.isfinite(right_pose).all(axis=(1, 2))
                    if right_pose is not None else np.ones(n, dtype=bool))
    right_valid = np.asarray(data.get("right_pad_valid", right_finite), dtype=bool)
    if right_valid.shape != (n,):
        raise ValueError("right_pad_valid must align with the right hand")
    result = {name: expand_array(name, value, n, data, left_valid, right_valid)
              for name, value in data.items()
              if name != "source_time_frames"}
    dense_frames = np.arange(2 * n - 1, dtype=np.int64)
    result[key] = dense_frames
    source_map = frames[0] + np.arange(2 * n - 1, dtype=float) * 0.5
    result["original_source_frame"] = source_map
    result["control_timestamps_s"] = dense_frames.astype(float) / fps
    if "source_timestamps_s" not in result:
        result["source_timestamps_s"] = source_map / fps
    result["is_interpolated"] = dense_frames % 2 == 1
    result["source_video_frame"] = frames[0] + dense_frames // 2
    result["source_video_frame_held"] = dense_frames % 2 == 1
    if "playback_fps" in result and np.asarray(result["playback_fps"]).ndim == 0:
        result["playback_fps"] = np.asarray(fps)
    return result

def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def write_npz(path, values):
    np.savez_compressed(path, **values)


def expand_video(source, target, source_frames, fps):
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"cannot open source video: {source}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(source_fps) or abs(source_fps - fps) > 0.05:
        capture.release()
        raise ValueError(f"video fps {source_fps:g} does not match pair fps {fps:g}")
    if int(source_frames[-1]) >= frame_count:
        capture.release()
        raise ValueError("source video does not cover the paired source frames")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise ValueError(f"cannot create expanded video: {target}")
    try:
        for i, frame in enumerate(source_frames):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"source video ended before original frame {int(frame)}")
            writer.write(image)
            if i < len(source_frames) - 1:
                writer.write(image)
    finally:
        capture.release()
        writer.release()


def map_frame(frame, first, last):
    value = int(frame)
    if value < first or value > last:
        raise ValueError(f"event frame {value} is outside the original timeline")
    return 2 * (value - first)


def remap_events(value, first, last):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in ("grasp_frame", "release_frame", "anchor_frame") and isinstance(item, int):
                out[key] = map_frame(item, first, last)
            elif key in ("source_frames", "source_window") and isinstance(item, list) and len(item) == 2:
                out[key] = [map_frame(item[0], first, last), map_frame(item[1], first, last)]
            elif key == "contact_frames" and isinstance(item, list):
                out[key] = [map_frame(x, first, last) for x in item]
            else:
                out[key] = remap_events(item, first, last)
        return out
    if isinstance(value, list):
        return [remap_events(item, first, last) for item in value]
    return value



def collect_event_frames(value, key=""):
    found = set()
    if isinstance(value, dict):
        for name, item in value.items():
            if name in ("grasp_frame", "release_frame", "anchor_frame") and isinstance(item, int):
                found.add(item)
            elif name in ("source_frames", "source_window", "contact_frames") and isinstance(item, list):
                found.update(int(frame) for frame in item)
            found.update(collect_event_frames(item, name))
    elif isinstance(value, list):
        for item in value:
            found.update(collect_event_frames(item, key))
    return found


def adjacent_summary(data, left_valid=None):
    result = {}
    for key in ("T_world_pad", "T_world_pad_left", "T_world_object"):
        if key not in data:
            continue
        poses = data[key]
        mask = np.ones(len(poses) - 1, bool)
        if key == "T_world_pad_left":
            mask = left_valid[:-1] & left_valid[1:]
        selected = np.flatnonzero(mask)
        pos = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) * 1000
        ori = np.array([
            np.degrees(np.linalg.norm(cv2.Rodrigues(
                poses[i, :3, :3].T @ poses[i + 1, :3, :3])[0]))
            for i in selected
        ])
        result[key] = {
            "valid_steps": int(len(selected)),
            "position_mm": {"p95": float(np.quantile(pos[mask], .95)) if mask.any() else None,
                            "max": float(pos[mask].max()) if mask.any() else None,
                            "path_mm": float(pos[mask].sum()) if mask.any() else 0.},
            "rotation_deg": {"p95": float(np.quantile(ori, .95)) if len(ori) else None,
                             "max": float(ori.max()) if len(ori) else None,
                             "path_deg": float(ori.sum()) if len(ori) else 0.},
        }
    for key in ("base_reference_se2", "base_se2"):
        if key in data:
            base = data[key]
            xy = np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1) * 1000
            yaw = np.degrees(np.abs(np.arctan2(np.sin(np.diff(base[:, 2])),
                                               np.cos(np.diff(base[:, 2])))))
            result[key] = {"xy_mm": {"p95": float(np.quantile(xy, .95)),
                                     "max": float(xy.max()), "path_mm": float(xy.sum())},
                           "yaw_deg": {"p95": float(np.quantile(yaw, .95)),
                                       "max": float(yaw.max()), "path_deg": float(yaw.sum())}}
    for key in ("grip", "grip_left"):
        if key in data:
            steps = np.max(np.abs(np.diff(data[key], axis=0)), axis=1) * 1000
            valid = np.ones(len(steps), bool)
            if key == "grip_left":
                valid = left_valid[:-1] & left_valid[1:]
            steps = steps[valid & np.isfinite(steps)]
            result[key] = {"valid_steps": int(len(steps)),
                           "max_finger_step_mm": {
                               "p95": float(np.quantile(steps, .95)) if len(steps) else None,
                               "max": float(steps.max()) if len(steps) else None,
                               "path_mm": float(steps.sum()) if len(steps) else 0.}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--stage0", type=Path, help="frozen stage0_trace.npz or package reference")
    parser.add_argument("--source-video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new dense package directory")
    args = parser.parse_args()

    package = args.package.resolve()
    output = args.out.resolve()
    if output.exists() or package == output or package in output.parents:
        raise ValueError("output must be a new directory outside the input package")
    pair_path = package / "paired_targets.npz"
    manifest_path = package / "agile_pair_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("input package must have agile_pair_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    pair = read_npz(pair_path)
    frames = np.asarray(pair["src_frames"], dtype=int)
    fps = float(np.asarray(pair["video_fps"]).reshape(-1)[0])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("video_fps must be positive")
    if manifest.get("pair_sha256") and manifest["pair_sha256"] != sha256(pair_path):
        raise ValueError("paired targets do not match the input manifest")
    source_hash = sha256(args.source_video)
    if manifest.get("source_video_sha256") and manifest["source_video_sha256"] != source_hash:
        raise ValueError("source video does not match the input manifest")
    geometry_path = package / "geometry.json"
    source_geometry = json.loads(geometry_path.read_text()) if geometry_path.is_file() else {}
    source_event_frames = collect_event_frames(manifest) | collect_event_frames(source_geometry)

    stage0 = args.stage0
    if stage0 is None:
        wanted = manifest.get("stage0_sha256")
        candidates = [path for path in package.rglob("*.npz")
                      if wanted and sha256(path) == wanted]
        if len(candidates) != 1:
            raise ValueError("pass --stage0; manifest hash did not identify one Stage 0 archive")
        stage0 = candidates[0].resolve()
    else:
        stage0 = stage0.resolve()
    if manifest.get("stage0_sha256") and sha256(stage0) != manifest["stage0_sha256"]:
        raise ValueError("Stage 0 trace does not match the input manifest")
    stage0_data = read_npz(stage0)
    if not any(np.array_equal(stage0_data.get(key), frames) for key in ("src_frames", "source_frames")):
        raise ValueError("Stage 0 trace does not match the paired source frames")

    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(package, output)
    try:
        stage0_rel = stage0.relative_to(package)
    except ValueError:
        stage0_rel = Path(stage0.name)
    stage0_out = output / stage0_rel
    if stage0.resolve() != (package / stage0_rel).resolve():
        stage0_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(stage0, stage0_out)

    dense_pair = expand_archive(pair, frames, fps)
    write_npz(output / "paired_targets.npz", dense_pair)

    expanded_files = []
    for path in sorted(output.rglob("*.npz")):
        if path == output / "paired_targets.npz":
            continue
        data = read_npz(path)
        axis = data.get("src_frames", data.get("source_frames"))
        if axis is not None and np.array_equal(axis, frames):
            dense = expand_archive(data, frames, fps)
            if "hand_observed" in dense:
                dense["hand_observed"][1::2] = False
            if "object_observed" in dense:
                dense["object_observed"][1::2] = False
            if "hand_filled" in dense:
                dense["hand_filled"][1::2] = True
            if "object_filled" in dense:
                visible = np.asarray(dense.get("object_visible", np.ones(2 * len(frames) - 1)), bool)
                dense["object_filled"][1::2] = visible[1::2]
            if "T_world_pad_left" in dense:
                finite = np.isfinite(dense["T_world_pad_left"]).all(axis=(1, 2))
                valid = np.asarray(dense.get("left_pad_valid", finite), bool)
                dense["left_pad_valid"] = valid
                if "hand_observed_left" not in dense:
                    dense["hand_observed_left"] = valid.copy()
                dense["hand_observed_left"][1::2] = False
                if "hand_filled_left" not in dense:
                    dense["hand_filled_left"] = valid & ~dense["hand_observed_left"]
                else:
                    dense["hand_filled_left"][1::2] = valid[1::2]
                if "hand_missing_left" not in dense:
                    dense["hand_missing_left"] = ~finite
                else:
                    dense["hand_missing_left"][1::2] = ~valid[1::2]
            if "playback_fps" in dense and np.asarray(dense["playback_fps"]).ndim == 0:
                dense["playback_fps"] = np.asarray(fps)
            write_npz(path, dense)
            expanded_files.append(str(path.relative_to(output)))

    if str(stage0_rel) not in expanded_files:
        dense_stage0 = expand_archive(stage0_data, frames, fps)
        if "hand_observed" in dense_stage0:
            dense_stage0["hand_observed"][1::2] = False
        if "object_observed" in dense_stage0:
            dense_stage0["object_observed"][1::2] = False
        if "hand_filled" in dense_stage0:
            dense_stage0["hand_filled"][1::2] = True
        if "object_filled" in dense_stage0:
            visible = np.asarray(dense_stage0.get("object_visible", np.ones(2 * len(frames) - 1)), bool)
            dense_stage0["object_filled"][1::2] = visible[1::2]
        if "T_world_pad_left" in dense_stage0:
            finite = np.isfinite(dense_stage0["T_world_pad_left"]).all(axis=(1, 2))
            valid = np.asarray(dense_stage0.get("left_pad_valid", finite), bool)
            dense_stage0["left_pad_valid"] = valid
            if "hand_observed_left" not in dense_stage0:
                dense_stage0["hand_observed_left"] = valid.copy()
            dense_stage0["hand_observed_left"][1::2] = False
            if "hand_filled_left" not in dense_stage0:
                dense_stage0["hand_filled_left"] = valid & ~dense_stage0["hand_observed_left"]
            else:
                dense_stage0["hand_filled_left"][1::2] = valid[1::2]
            if "hand_missing_left" not in dense_stage0:
                dense_stage0["hand_missing_left"] = ~finite
            else:
                dense_stage0["hand_missing_left"][1::2] = ~valid[1::2]
        dense_stage0["playback_fps"] = np.asarray(fps)
        write_npz(stage0_out, dense_stage0)
        expanded_files.append(str(stage0_rel))

    video_out = output / "source_2x.mp4"
    expand_video(args.source_video, video_out, frames, fps)
    video_hash = sha256(video_out)
    video_capture = cv2.VideoCapture(str(video_out))
    video_rows = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = float(video_capture.get(cv2.CAP_PROP_FPS))
    video_capture.release()
    if video_rows != 2 * len(frames) - 1 or abs(video_fps - fps) > 0.05:
        raise ValueError("expanded video row count or FPS does not match the dense timeline")

    for path in [output / "paired_targets.npz", *(output / name for name in expanded_files)]:
        data = read_npz(path)
        if "source_video_sha256" in data and np.asarray(data["source_video_sha256"]).ndim == 0:
            data["source_video_sha256"] = np.asarray(video_hash)
            write_npz(path, data)

    if geometry_path.is_file():
        geometry = remap_events(source_geometry, int(frames[0]), int(frames[-1]))
        (output / "geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")

    pair_hash = sha256(output / "paired_targets.npz")
    stage0_hash = sha256(stage0_out)
    seed_path = output / "execution_seed.npz"
    seed_hash = sha256(seed_path) if seed_path.is_file() else None
    manifest["pair_sha256"] = pair_hash
    manifest["stage0_sha256"] = stage0_hash
    manifest["source_video_sha256"] = video_hash
    for window in manifest.get("windows", []):
        if "source_frames" in window:
            window["source_frames"] = remap_events(
                {"source_frames": window["source_frames"]},
                int(frames[0]), int(frames[-1]))["source_frames"]
    handoff = manifest.get("execution_handoff")
    if handoff is not None:
        handoff["pair_sha256"] = pair_hash
        handoff["stage0_sha256"] = stage0_hash
        if seed_hash is not None:
            handoff["seed_sha256"] = seed_hash
        handoff["grasp_frame"] = map_frame(
            handoff["grasp_frame"], int(frames[0]), int(frames[-1]))
        handoff["release_frame"] = map_frame(
            handoff["release_frame"], int(frames[0]), int(frames[-1]))
    manifest["timeline_expansion"] = {
        "method": "2x shared control rows; original rows at even indices",
        "original_source_video_sha256": source_hash,
        "expanded_source_video_sha256": video_hash,
        "original_frame_count": len(frames),
        "expanded_frame_count": 2 * len(frames) - 1,
        "video_fps": fps,
        "inserted_targets_are_interpolated": True,
        "inserted_source_images_are_held": True,
        "source_frame_map_key": "original_source_frame",
    }
    manifest_path = output / "agile_pair_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    left_before = np.asarray(pair.get(
        "left_pad_valid",
        np.isfinite(pair.get("T_world_pad_left", np.full((len(frames), 4, 4), np.nan))).all(axis=(1, 2))), bool)
    left_after = np.asarray(dense_pair.get(
        "left_pad_valid",
        np.isfinite(dense_pair.get("T_world_pad_left", np.full((2 * len(frames) - 1, 4, 4), np.nan))).all(axis=(1, 2))), bool)
    channels_before = adjacent_summary(pair, left_before)
    channels_after = adjacent_summary(dense_pair, left_after)
    checks = {}
    for key, value in pair.items():
        a = np.asarray(value)
        if a.ndim and a.shape[0] == len(frames) and key not in ("src_frames", "source_frames", "source_time_frames"):
            expanded = np.asarray(dense_pair[key])
            checks[key] = bool(np.array_equal(expanded[::2], a, equal_nan=a.dtype.kind in "fc"))
            if not checks[key]:
                raise ValueError(f"original rows changed during expansion: {key}")
    source_map_exact = np.array_equal(dense_pair["original_source_frame"][::2], frames)
    if not source_map_exact or not all(checks.values()):
        raise ValueError("original rows or source-frame map changed")

    report = {
        "input_package": str(package),
        "output_package": str(output),
        "stage0_trace": str(stage0_out),
        "expanded_source_video": str(video_out),
        "source_video_sha256": source_hash,
        "expanded_video_sha256": video_hash,
        "fps": fps,
        "original_frame_count": len(frames),
        "expanded_frame_count": 2 * len(frames) - 1,
        "duration_s": {
            "original": float((len(frames) - 1) / fps),
            "expanded": float((2 * len(frames) - 2) / fps),
            "ratio": 2.0,
        },
        "original_source_frame": {
            "first": float(frames[0]), "last": float(frames[-1]),
            "inserted_rows": int(len(frames) - 1),
        },
        "event_map": {str(frame): map_frame(
            frame, int(frames[0]), int(frames[-1]))
            for frame in sorted(source_event_frames)},
        "expanded_archives": expanded_files,
        "original_rows_exact": checks,
        "source_frame_map_even_rows_exact": source_map_exact,
        "source_video_rows_held": int(len(frames) - 1),
        "adjacent_steps_before": channels_before,
        "adjacent_steps_after": channels_after,
        "pair_sha256": pair_hash,
        "stage0_sha256": stage0_hash,
        "execution_seed_sha256": seed_hash,
        "manifest_source_video_sha256": manifest["source_video_sha256"],
    }
    report_path = output / "timeline_expansion_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    rows = np.arange(2 * len(frames) - 1, dtype=np.int64)
    np.savez_compressed(
        output / "timeline_map.npz",
        control_frame=rows,
        original_source_frame=frames[0] + rows * 0.5,
        control_timestamps_s=rows / fps,
        is_interpolated=rows % 2 == 1,
        source_video_frame=frames[0] + rows // 2,
        source_video_frame_held=rows % 2 == 1,
    )
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

