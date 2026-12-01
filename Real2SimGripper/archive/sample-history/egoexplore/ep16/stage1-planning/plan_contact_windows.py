#!/usr/bin/env python3
"""Propose source-indexed hand/object windows from frozen Stage 0 evidence."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh


def runs(mask, source, stride):
    ids = np.flatnonzero(mask)
    groups = []
    for index in ids:
        index = int(index)
        if not groups or source[index] - source[groups[-1][-1]] > stride * 1.5:
            groups.append([index])
        else:
            groups[-1].append(index)
    return [group for group in groups if len(group) >= 2]


def scale_is_valid(value):
    return bool(np.isfinite(value) and value > 0)


def target_consumable(scale_ok, geometry_ok, support_ok, evidence_count):
    return bool(scale_ok and geometry_ok and support_ok and evidence_count >= 2)


def median_transform(transforms):
    from scipy.spatial.distance import cdist
    from scipy.spatial.transform import Rotation
    rotations = Rotation.from_matrix(transforms[:, :3, :3])
    angles = cdist(rotations.as_rotvec(), rotations.as_rotvec())
    out = transforms[int(np.argmin(angles.sum(axis=1)))].copy()
    out[:3, 3] = np.median(transforms[:, :3, 3], axis=0)
    return out


def bool_value(value):
    return str(value).strip().lower() in {"1", "true", "yes"}


def self_test():
    source = np.arange(12) * 6
    observed = np.ones(12, bool)
    contact = np.zeros(12, bool)
    contact[1:4] = True
    contact[7:11] = True
    assert runs(contact & observed, source, 6) == [[1, 2, 3], [7, 8, 9, 10]]
    observed[8] = False
    assert runs(contact & observed, source, 6) == [[1, 2, 3], [9, 10]]
    assert target_consumable(True, True, True, 2)
    assert not scale_is_valid(0.0) and not scale_is_valid(float("nan"))
    assert not target_consumable(False, True, True, 2)
    assert not target_consumable(True, True, False, 2)
    print("self-test passed: separated contacts, missing-frame split, bad-scale/support holds")


def support_assessment(mesh, cloud, object_poses, indices, extents, source_frames):
    samples, gaps = [], []
    tolerance = 0.5 * float(np.min(extents))
    margin = 0.5 * float(np.max(extents))
    for index in indices:
        pose = object_poses[index]
        world = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
        bottom = float(world[:, 2].min())
        local = cloud[(cloud[:, 0] >= world[:, 0].min() - margin)
                      & (cloud[:, 0] <= world[:, 0].max() + margin)
                      & (cloud[:, 1] >= world[:, 1].min() - margin)
                      & (cloud[:, 1] <= world[:, 1].max() + margin)
                      & (cloud[:, 2] < bottom + tolerance)
                      & (cloud[:, 2] > bottom - 2 * float(np.max(extents)))]
        if len(local):
            plane_z = float(np.percentile(local[:, 2], 90))
            gaps.append(bottom - plane_z)
            samples.append(len(local))
    gap = float(np.median(gaps)) if gaps else None
    supported = bool(gap is not None and np.isfinite(gap) and -tolerance <= gap <= tolerance)
    return {"source_frames": [int(source_frames[i]) for i in indices],
            "status": "supported_candidate" if supported else "not_confirmed",
            "scene_points_per_frame_median": float(np.median(samples)) if samples else 0,
            "mesh_bottom_to_local_scene_surface_gap_m": gap,
            "tolerance_m": tolerance, "physical_support_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("trace", "mesh", "frame-errors", "sam3-track", "scene-points", "ef3r",
                 "provenance", "hand-projection", "support-probe", "out"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if any(getattr(args, name.replace("-", "_")) is None for name in
           ("trace", "mesh", "frame_errors", "sam3_track", "scene_points", "ef3r", "provenance", "hand_projection", "out")):
        parser.error("all input paths and --out are required")

    provenance = json.loads(args.provenance.read_text())
    trace = np.load(args.trace, allow_pickle=False)
    source = np.asarray(trace["src_frames"], dtype=np.int64)
    if len(source) < 3 or np.any(np.diff(source) <= 0):
        raise ValueError("Stage0 source frame IDs must be strictly increasing")
    stride = int(np.median(np.diff(source)))
    scale = float(provenance["raw_RAS_scale_m_per_unit"])
    scale_ok = scale_is_valid(scale)

    with args.frame_errors.open(newline="") as stream:
        error_rows = {int(row["source_frame"]): row for row in csv.DictReader(stream)}
    if set(source.tolist()) - error_rows.keys():
        raise ValueError("frame-error CSV does not cover every Stage0 source frame")
    trace_hand = np.asarray(trace["hand_observed"], dtype=bool)
    trace_object = np.asarray(trace["object_observed"], dtype=bool)
    csv_hand = np.array([bool_value(error_rows[int(frame)]["hand_observed"]) for frame in source])
    csv_object = np.array([bool_value(error_rows[int(frame)]["object_observed"]) for frame in source])
    if not np.array_equal(trace_hand, csv_hand) or not np.array_equal(trace_object, csv_object):
        raise ValueError("Stage0 trace and render CSV observed flags disagree")

    track_meta = json.loads((args.sam3_track / "frames.json").read_text())
    if Path(track_meta["source"]).resolve() != Path(provenance["source"]).resolve():
        raise ValueError("SAM3 track and Stage0 trace refer to different source videos")
    asset = json.loads((Path(provenance["bottle_asset"]).parent / "reconstruction.json").read_text())
    object_id = int(asset["track_id"])
    with (args.sam3_track / "tracks.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["track_id"]) == object_id]
    masks = {int(row["source_frame"]): row for row in rows}
    sam_observed = np.array([int(frame) in masks for frame in source])
    if np.any(trace_object & ~sam_observed):
        raise ValueError("object-observed trace sample lacks the associated exact SAM3 mask")
    object_observed = trace_object & csv_object & sam_observed

    projections = {int(row["source_frame"]): row for row in json.loads(args.hand_projection.read_text())}
    hand_names = ("left", "right")
    image_overlap = {name: np.array([int(frame) in projections
                    and projections[int(frame)][name]["nearest_tip_px"] == 0
                    for frame in source], dtype=bool) for name in hand_names}

    ef = torch.load(args.ef3r, map_location="cpu", weights_only=True, mmap=True)
    ef_source = np.asarray(ef["source_frame_indices"], dtype=np.int64)
    if not np.array_equal(ef_source, np.arange(len(ef_source))):
        raise ValueError("EF3R source-frame mapping is not exact contiguous source indexing")
    ef_valid = ef["hand_metric_valid_full"][source].numpy()
    ef_unfilled = ~ef["hand_missing_fill_full"][source].numpy()
    joints = ef["hand_joint_xyz_metric_full"][source].numpy()
    cameras = np.asarray(trace["T_world_source_camera"], dtype=float)
    repo = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repo / "examples/egoexplore/ep5/replay-oven-agile.fill-high"))
    from cb_svd_retarget import svd_gripper_pose

    T_obj = np.asarray(trace["T_world_object"], dtype=float)
    T_hand = {"right": np.asarray(trace["T_world_pad"], dtype=float).copy(),
              "left": np.broadcast_to(np.eye(4), (len(source), 4, 4)).copy()}
    grip = {"right": np.asarray(trace["grip"], dtype=float).copy(),
            "left": np.zeros((len(source), 2), dtype=float)}
    hand_valid = {name: ef_valid[:, index] & ef_unfilled[:, index]
                  for index, name in enumerate(hand_names)}
    hand_valid["right"] &= trace_hand & csv_hand
    for i, frame in enumerate(source):
        if not hand_valid["left"][i]:
            continue
        world_joints = joints[i, 0, [0, 4, 8]] @ cameras[i, :3, :3].T + cameras[i, :3, 3]
        pos, rotation, aperture = svd_gripper_pose(*world_joints, prefix="left")
        T_hand["left"][i, :3, :3] = rotation
        T_hand["left"][i, :3, 3] = pos
        grip["left"][i] = aperture
    hand_observed = {name: hand_valid[name] & object_observed for name in hand_names}

    mesh = trimesh.load(args.mesh, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=float)
    bounds, extents = mesh.bounds, mesh.extents
    geometry_ok = bool(len(vertices) and np.isfinite(vertices).all()
                       and np.isfinite(extents).all() and np.all(extents > 0))
    near_limit = 0.5 * float(np.min(extents))
    object_xyz = T_obj[:, :3, 3]
    dt = np.diff(source) / float(trace["video_fps"])
    obj_speed = np.r_[np.nan, np.linalg.norm(np.diff(object_xyz, axis=0), axis=1) / dt]
    speed_floor = 0.1 * float(np.min(extents)) / float(np.median(dt))
    near, gaps, rel_speed = {}, {}, {}
    for name in hand_names:
        rel = np.einsum("nji,nj->ni", T_obj[:, :3, :3], T_hand[name][:, :3, 3] - T_obj[:, :3, 3])
        outside = np.maximum(np.maximum(bounds[0] - rel, rel - bounds[1]), 0.0)
        gaps[name] = np.linalg.norm(outside, axis=1)
        near[name] = (gaps[name] <= near_limit) | image_overlap[name]
        hand_delta = np.diff(T_hand[name][:, :3, 3], axis=0)
        rel_delta = np.diff(object_xyz - T_hand[name][:, :3, 3], axis=0)
        rel_speed[name] = np.r_[np.nan, np.linalg.norm(rel_delta, axis=1) / dt]

    episodes = []
    for name in hand_names:
        for segment in runs(near[name] & hand_observed[name], source, stride):
            coupled = [i for i in segment if np.isfinite(obj_speed[i]) and obj_speed[i] > speed_floor
                       and np.isfinite(rel_speed[name][i]) and rel_speed[name][i] <= 0.35 * obj_speed[i]]
            episodes.append({"hand": name, "indices": segment, "coupled": coupled})
    episodes.sort(key=lambda item: (item["indices"][0], item["hand"]))
    group_gap = max(stride * 3, int(round(float(trace["video_fps"]))))
    episode_groups = []
    for episode in episodes:
        if not episode_groups or source[episode["indices"][0]] - source[max(i for e in episode_groups[-1] for i in e["indices"])] > group_gap:
            episode_groups.append([episode])
        else:
            episode_groups[-1].append(episode)
    group_by_episode = {id(episode): group_index for group_index, group in enumerate(episode_groups)
                        for episode in group}

    image_or_observed_near = object_observed & (
        image_overlap["left"] | image_overlap["right"]
        | ((gaps["left"] <= near_limit) & hand_valid["left"])
        | ((gaps["right"] <= near_limit) & hand_valid["right"]))
    rest_mask = object_observed & ~image_or_observed_near & np.isfinite(obj_speed) & (obj_speed <= speed_floor)
    rest_runs = runs(rest_mask, source, stride)
    cloud = np.load(args.scene_points, allow_pickle=False)["xyz"].astype(float)
    probe_rows = json.loads(args.support_probe.read_text()) if args.support_probe else []

    def support_for(ids, side="nearest", anchor_source=None):
        if ids:
            result = support_assessment(mesh, cloud, T_obj, ids, extents, source)
            anchor = int(source[ids[0] if side == "after" else ids[-1]])
        else:
            result = {"source_frames": [], "status": "not_confirmed",
                      "scene_points_per_frame_median": 0, "mesh_bottom_to_local_scene_surface_gap_m": None,
                      "tolerance_m": 0.5 * float(np.min(extents)), "physical_support_verified": False}
            anchor = int(anchor_source) if anchor_source is not None else None
        if anchor is None:
            return result
        eligible = [row for row in probe_rows if
                    (int(row["source_frame"]) >= anchor if side == "after" else int(row["source_frame"]) <= anchor)]
        if eligible:
            row = min(eligible, key=lambda item: abs(int(item["source_frame"]) - anchor))
            peaks = row.get("horizontal_surface_peaks", [])
            dominant = max(peaks, key=lambda item: item["votes"]) if peaks else None
            gap = float(dominant["mesh_bottom_delta_m"]) if dominant else None
            result["independent_source_reprojection_probe"] = {
                "source_frame": int(row["source_frame"]), "surface_votes": int(row["surface_votes"]),
                "dominant_surface_gap_candidate_m": gap,
                "dominant_surface_votes": int(dominant["votes"]) if dominant else 0,
                "closest_surface_gap_m": min((float(p["mesh_bottom_delta_m"]) for p in peaks), default=None),
                "surface_contact_verified": False, "height_is_candidate_only": True}
            probe_pass = bool(gap is not None and abs(gap) <= result["tolerance_m"])
            result["independent_support_pass"] = probe_pass
            result["status"] = "supported_candidate" if probe_pass else "not_confirmed"
        elif args.support_probe:
            result["independent_support_probe"] = "no adjacent exact source probe"
            result["independent_support_pass"] = False
            result["status"] = "not_confirmed"
        else:
            result["independent_support_probe"] = "not supplied; local static-cloud test only"
            result["independent_support_pass"] = bool(result["status"] == "supported_candidate")
        return result

    def opposed_surface_geometry(target):
        axis = target[:3, 1]
        projection = vertices @ axis
        lo, hi = float(projection.min()), float(projection.max())
        band = max((hi - lo) * 0.05, 1e-4)
        a = vertices[projection <= lo + band].mean(axis=0)
        b = vertices[projection >= hi - band].mean(axis=0)
        return {"axis_object": axis.tolist(), "contact_a_object_m": a.tolist(),
                "contact_b_object_m": b.tolist(), "opposed_span_m": hi - lo,
                "status": "mesh-derived candidate; not physically verified"}

    def make_window(window_id, kind, episode, indices, contact_indices, release_indices=None, support=None):
        name = episode["hand"]
        contact = [i for i in contact_indices if hand_observed[name][i]]
        rel = np.linalg.inv(T_obj[contact]) @ T_hand[name][contact] if len(contact) else np.empty((0, 4, 4))
        target_matrix = median_transform(rel) if len(rel) >= 2 and geometry_ok else None
        target = target_matrix.tolist() if target_matrix is not None else None
        joint = np.median(grip[name][contact], axis=0).tolist() if contact else None
        score = [float(torch.sigmoid(ef["vertex_contact_logits"][int(source[i]),
                         0 if name == "left" else 1].float()).max().item()) for i in contact]
        coupled = [int(source[i]) for i in episode["coupled"] if i in contact]
        world_near = [int(source[i]) for i in contact if gaps[name][i] <= near_limit]
        image_near = [int(source[i]) for i in contact if image_overlap[name][i]]
        support_ok = bool(support and support["status"] == "supported_candidate")
        return {"window_id": window_id, "object_id": f"sam3_track_{object_id}",
                "source_hand": name, "event_type": kind,
                "source_frames": [int(source[i]) for i in indices],
                "contact_evidence_frames": [int(source[i]) for i in contact],
                "motion_coupled_frames": coupled,
                "release_evidence_frames": [int(source[i]) for i in release_indices or []],
                "status": "proposed", "physically_verified": False,
                "consumable": target_consumable(scale_ok, geometry_ok, support_ok, len(contact)),
                "T_object_pad": target, "grip": joint,
                "opposed_surface_geometry": opposed_surface_geometry(target_matrix) if target_matrix is not None else None,
                "support": support,
                "evidence": {"world_object_surface_near_frames": world_near,
                             "2d_tip_inside_SAM3_mask_frames_unverified": image_near,
                             "object_surface_gap_p50_m": float(np.median(gaps[name][contact])) if contact else None,
                             "EF3R_vertex_contact_probability_max_p50_unverified": float(np.median(score)) if score else None,
                             "exact_unfilled_hand_object_samples": len(contact),
                             "candidate_only_no_physical_contact_claim": True}}

    windows = []
    for eidx, episode in enumerate(episodes):
        inds = episode["indices"]
        lo, hi = inds[0], inds[-1]
        group_index = group_by_episode[id(episode)]
        if group_index > 0:
            kind = "regrasp_candidate"
        elif eidx == 0:
            kind = "carry_continuation"
        else:
            kind = "handoff_or_hold_candidate"
        approach = []
        j = lo - 1
        while j >= 0 and source[lo] - source[j] <= stride * 3 and hand_observed[episode["hand"]][j] and near[episode["hand"]][j]:
            approach.append(j); j -= 1
        window_indices = sorted(set(approach + inds))
        support_before = next((r for r in reversed(rest_runs) if r[-1] < lo), [])
        support = support_for(support_before[-5:], "before") if support_before else None
        windows.append(make_window(f"interaction_{eidx+1}", kind, episode, window_indices, inds, support=support))



    interactions = []
    for group_index, group in enumerate(episode_groups):
        group_inds = sorted({i for episode in group for i in episode["indices"]})
        last = group_inds[-1]
        if group_index == 0:
            support_frames = []
            for i in range(last + 1, len(source)):
                if support_frames and source[i] - source[support_frames[-1]] > stride * 1.5:
                    break
                if object_observed[i] and not image_overlap["left"][i] and not image_overlap["right"][i]:
                    support_frames.append(i)
                if len(support_frames) == 5:
                    break
            support = support_for(support_frames, "after", int(source[last])) if support_frames else None
        else:
            first = group_inds[0]
            prior_rest = next((r for r in reversed(rest_runs) if r[-1] < first), [])
            support_frames = prior_rest[-5:]
            support = support_for(support_frames, "before", int(source[first]))
        interaction_type = "carry_continuation" if group_index == 0 else "regrasp_candidate"
        interactions.append({"group_id": f"object_interaction_{group_index+1}",
                             "event_type": interaction_type,
                             "window_ids": [f"interaction_{episodes.index(episode)+1}" for episode in group],
                             "source_frames": [int(source[i]) for i in group_inds],
                             "contact_evidence_frames": sorted({int(source[i]) for episode in group for i in episode["indices"]}),
                             "status": "proposed", "physically_verified": False,
                             "initial_closure_claimed": False if group_index == 0 else None,
                             "release_disposition": "unresolved" if group_index == 0 else "not_this_event",
                             "release_evidence_frames": [],
                             "support": support,
                             "release_resolution": "unresolved" if group_index == 0 else None,
                             "interpretation": "overlapping or nearby hand-object evidence is grouped; individual hand samples remain exact and are not interpolated"})
    if interactions:
        interactions[0]["release_reason_unresolved"] = "right-hand disappearance is only a handover cue; later left-hand proximity exists, while support geometry and post-release stationarity remain unverified"
    if windows:
        first = next((window for window in windows if window["event_type"] == "carry_continuation"), None)
        if first:
            first["initial_closure_claimed"] = False
            first["interpretation"] = "carry continues from a prior hold; no new closure is asserted"
    report = {"schema_version": "stage1.contact_windows.v1",
              "baseline_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
              "source": provenance["source"],
              "source_frame_ids": source.astype(int).tolist(), "object_id": f"sam3_track_{object_id}",
              "source_frame_step": stride, "observed_pair_counts": {
                  name: int(hand_observed[name].sum()) for name in hand_names},
              "metric_geometry": {"raw_RAS_scale_m_per_unit": scale, "positive_finite_scale": scale_ok,
                                  "mesh_extent_m": extents.tolist(), "geometry_valid": geometry_ok,
                                  "proximity_tolerance_m": near_limit},
              "interactions": interactions, "windows": windows,
              "gate_summary": {"any_candidate_consumable": any(w["consumable"] for w in windows),
                               "physical_verification_complete": False},
              "provenance": {"trace": str(args.trace), "frame_errors": str(args.frame_errors),
                             "sam3_track": str(args.sam3_track), "hand_projection": str(args.hand_projection), "support_probe": str(args.support_probe) if args.support_probe else None,
                             "mesh": str(args.mesh), "scene_points": str(args.scene_points),
                             "ef3r": str(args.ef3r), "interpolated_hand_samples_used": False,
                             "2d_overlap_is_not_physical_contact": True}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "windows": len(windows),
                      "types": [w["event_type"] for w in windows],
                      "consumable": report["gate_summary"]["any_candidate_consumable"]}, indent=2))


if __name__ == "__main__":
    main()
