#!/usr/bin/env python3
"""Score world-XY release-station candidates from a measured replay state."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "pipeline/agent6/test/checks"))
from check_task_view import read_episode


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def score_offsets(offsets, heads, objects, intrinsic, width, height):
    origins = heads[:, :3, 3]
    rotations = heads[:, :3, :3]
    delta = objects[None, :, :] - origins[None, :, :]
    delta = delta - np.pad(offsets, ((0, 0), (0, 1)))[:, None, :]
    # Translation-only candidates reuse the measured release joints and head rotation.
    xyz = np.einsum("nji,mnj->mni", rotations, delta)
    forward, left, up = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    homogeneous = np.einsum(
        "ij,mnj->mni", intrinsic,
        np.stack((-left, -up, forward), axis=-1))
    uv = homogeneous[..., :2] / np.where(
        np.abs(homogeneous[..., 2:3]) > 1e-12, homogeneous[..., 2:3], np.nan)
    visible = ((forward > 0) & np.isfinite(uv).all(axis=-1)
               & (uv[..., 0] >= 0) & (uv[..., 0] < width)
               & (uv[..., 1] >= 0) & (uv[..., 1] < height))
    center_error = np.linalg.norm(
        uv - np.array([width / 2., height / 2.]), axis=-1)
    center_error = np.where(np.isfinite(center_error), center_error,
                            2. * np.hypot(width, height))
    return visible.sum(axis=1), center_error.mean(axis=1), uv


def inspect(run, package, output):
    episode_path = run / "episode/episode.hdf5"
    physics = run / "physics"
    trace_path = physics / "multicontact_trace.npz"
    pair_path = package / "paired_targets.npz"
    geometry_path = package / "geometry.json"
    for path in (episode_path, trace_path, pair_path, geometry_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    episode = read_episode(episode_path)
    pair_sha = sha256(pair_path)
    geometry_sha = sha256(geometry_path)
    if geometry_sha != sha256(run / "episode/frozen/package/geometry.json"):
        raise ValueError("release station geometry differs from the frozen replay package")
    trace_sha = sha256(trace_path)
    verdict = json.loads((physics / "verdict.json").read_text())
    if pair_sha != episode["pair_sha256"] or verdict.get("loaded_pair_sha256") != pair_sha:
        raise ValueError("baseline replay and requested source pair do not match")
    if trace_sha != episode["trace_sha256"]:
        raise ValueError("baseline episode and replay trace do not match")
    for name in ("agile_pair_manifest.json", "augmentation.json"):
        receipt = package / name
        if receipt.is_file() and json.loads(receipt.read_text()).get("pair_sha256") != pair_sha:
            raise ValueError(f"source pair differs from {name}")

    with h5py.File(episode_path, "r") as h:
        release = np.asarray(h["events/authorized_release"][:], bool)
        rows = np.asarray(h["timeline/replay_row"][:], int)
        frames = np.asarray(h["timeline/execution_frame"][:], int)
        heads = np.asarray(h["vision/T_world_head_sapien"][:], float)
        objects = np.asarray(h["object/T_world_object"][:, :3, 3], float)
        intrinsic = np.asarray(h["vision/K_head"][:], float)
        width, height = np.asarray(h["vision/head_size_wh"][:], int)
        q_actual = np.asarray(h["state/q_actual"][:], float)
        base_actual = np.asarray(h["state/base_world_se2"][:], float)
    selected = np.flatnonzero(release)
    if not len(selected):
        raise ValueError("baseline replay has no authorized release rows")
    if heads.shape != (len(rows), 4, 4) or q_actual.shape[0] != len(rows):
        raise ValueError("measured release states do not align with replay rows")

    geometry = json.loads(geometry_path.read_text())
    maximum = float(geometry.get("base_reference_xy_tolerance_m", .35))
    if not np.isfinite(maximum) or maximum <= 0.:
        raise ValueError("configured XY station range must be finite and positive")
    step = .005
    # ponytail: 5 mm grid, discrete candidate resolution; use a continuous optimizer if finer placement matters.
    ticks = int(np.floor(maximum / step + 1e-9))
    values = np.arange(-ticks, ticks + 1, dtype=float) * step
    offsets = np.array([(x, y) for x in values for y in values
                        if np.hypot(x, y) <= maximum + 1e-9], float)
    offsets = np.vstack((offsets, [0., 0.])) if not np.any(np.all(offsets == 0., axis=1)) else offsets
    release_heads = heads[selected]
    release_objects = objects[selected]
    visible_count, center_error, uv = score_offsets(
        offsets, release_heads, release_objects, intrinsic, int(width), int(height))
    distance = np.linalg.norm(offsets, axis=1)
    origin = int(np.flatnonzero(np.all(offsets == 0., axis=1))[0])
    if visible_count[origin] == len(selected):
        ranking = sorted(range(len(offsets)), key=lambda i: (
            -int(visible_count[i]), float(distance[i]), float(center_error[i])))
    else:
        ranking = sorted(range(len(offsets)), key=lambda i: (
            -int(visible_count[i]), float(center_error[i]), float(distance[i])))
    winner = ranking[0]
    q_hash = hashlib.sha256(np.asarray(q_actual[selected], dtype="<f8").tobytes()).hexdigest()
    report = {
        "method": "same-trajectory offline second-pass station scoring",
        "source_pair_sha256": pair_sha,
        "geometry_sha256": geometry_sha,
        "baseline_trace_sha256": trace_sha,
        "baseline_run": str(run),
        "source_package": str(package),
        "object_id": episode["object_id"],
        "scoring_assumption": {
            "release_joints": "measured state/q_actual held fixed",
            "head_pose": "measured vision/T_world_head_sapien; translated by candidate world XY",
            "object_trajectory": "measured baseline object centers held fixed",
            "search_range": "pair geometry base_reference_xy_tolerance_m radial bound",
        },
        "release_state": {
            "count": int(len(selected)),
            "replay_rows": rows[selected].tolist(),
            "source_frames": frames[selected].tolist(),
            "joint_width": int(q_actual.shape[1]),
            "q_actual_sha256": q_hash,
            "measured_base_world_se2_first_m": base_actual[selected[0]].tolist(),
            "origin_centers_in_view": int(visible_count[origin]),
            "origin_total": int(len(selected)),
            "origin_center_uv_px": uv[origin].tolist(),
        },
        "search": {
            "max_offset_m": maximum,
            "step_m": step,
            "candidate_count": int(len(offsets)),
            "full_center_solution_within_range": bool(visible_count[winner] == len(selected)),
        },
        "selected": {
            "offset_world_xy_m": offsets[winner].tolist(),
            "centers_in_view": int(visible_count[winner]),
            "total_release_rows": int(len(selected)),
            "mean_center_error_px": float(center_error[winner]),
            "offset_norm_m": float(distance[winner]),
            "exploratory_only": bool(distance[winner] > 0. and visible_count[winner] <= visible_count[origin]),
            "promotion_eligible": bool(visible_count[winner] == len(selected)),
        },
        "top_candidates": [
            {"offset_world_xy_m": offsets[i].tolist(),
             "centers_in_view": int(visible_count[i]),
             "mean_center_error_px": float(center_error[i]),
             "offset_norm_m": float(distance[i])}
            for i in ranking[:8]
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Baseline run with episode/episode.hdf5 and physics/")
    parser.add_argument("package", type=Path, help="Exact source pair package used by the baseline")
    parser.add_argument("output", type=Path, help="Candidate score JSON path")
    args = parser.parse_args()
    print(json.dumps(inspect(args.run, args.package, args.output), indent=2, allow_nan=False))
