#!/usr/bin/env python3
"""Round 5 Stage 1 inputs builder (data-driven; every number from measured evidence).

456: reuse the verified round-3 AGILE windows/corrections byte-identically and
     rebind them to the round-4 first-pass frozen Stage 0 (only stage0_sha256 and
     the local file layout change; native AGILE artifacts are referenced by
     absolute path so their hashes still verify).

ep4: rebuild the geometric contact windows from measured evidence only:
       * bench rest height  = A04 drop test rest_origin_z (physics-measured)
       * mesh centre offset = visual mesh bounds mean (origin sits on the bottom face)
       * close frame        = window structure (pad reaches flask when weight==1)
       * grip open frame    = source grip>0.04 evidence (F822-825)
       * place pose         = the F825 depth-anchored observed object row
       * carry heights      = source hand pad motion (matches F621/F699 anchors)
     Two windows: grasp_lift [556,640] and place_release [795,840].

Writes round5/<sample>/<run>/stage1_inputs/{agile_windows.json, corrections, world_registration.json}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
FC = ROOT / "examples/r1_multicontact/runs/five-case-review"
R3 = FC / "round3"
R4 = FC / "round4"
R5 = FC / "round5"
R6 = FC / "round6"
sys.path.insert(0, str(ROOT / "examples/egoexplore/video_to_r1"))
from corridor_seam import _grasp_q_for_width, grasp_aligned_pad  # noqa: E402

GRIP_MAX = 0.05


def h256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_456(run_dir: Path):
    src = R3 / "456"
    inputs = run_dir / "stage1_inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "agile_windows.json").read_text())
    new_stage0 = R4 / "456/stage0-firstpass-v1/stage0_trace.npz"
    actual_hash = h256(new_stage0)
    # Copy the correction npz files + world registration evidence next to the new
    # windows JSON (bytes unchanged -> correction_sha256 / world_registration
    # hash checks still pass); native AGILE dirs keep their absolute reference.
    for w in meta["windows"]:
        corr = (src / w["correction"]).resolve()
        shutil.copy2(corr, inputs / w["correction"])
        w["correction"] = w["correction"]  # relative to this directory now
        w["native_aligned"] = str((src / w["native_aligned"]).resolve())
    shutil.copy2(src / meta["world_registration_evidence"],
                 inputs / meta["world_registration_evidence"])
    old_hash = meta["stage0_sha256"]
    meta["stage0_sha256"] = actual_hash
    meta["round5_note"] = (
        "Windows/corrections byte-identical to round3/456 (verified AGILE); rebound to the "
        f"round4 first-pass frozen Stage 0 (stage0_sha256 {old_hash[:12]}... -> {actual_hash[:12]}...). "
        "Native AGILE artifacts referenced by absolute path, hashes unchanged.")
    (inputs / "agile_windows.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"456": {"stage0_sha256": actual_hash, "inputs": str(inputs)}}, indent=2))
    return inputs / "agile_windows.json"


def build_ep4(run_dir: Path, *, round6: bool = False):
    inputs = run_dir / "stage1_inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    trace_path = R4 / "ep4/stage0-firstpass-v1/stage0_trace.npz"
    with np.load(trace_path, allow_pickle=False) as d:
        frames = np.asarray(d["src_frames"], int)
        pad = np.asarray(d["T_world_pad"], float)
        obj = np.asarray(d["T_world_object"], float)
        obj_obs = np.asarray(d["object_observed"], bool)
    drop = json.loads((R5 / "scripts/drop_test_ep4.json").read_text())
    rest_z = float(drop["rest_origin_z"])
    centre_off = np.asarray(drop["mesh_centre_offset_xyz"], float)
    fid = {int(f): i for i, f in enumerate(frames)}

    geo = json.loads((R4 / "ep4/geometric-v1/pair/geometry.json").read_text())
    object_id = "ep4_small_source_flask"
    support_id = "source_black_bench"
    template = R4 / "ep4/geometric-v1/pair/paired_targets.npz"

    seat_pose = obj[fid[531]].copy()      # depth-consistent seated xy/rot (fill)
    seat_pose[2, 3] = rest_z              # origin pinned to the measured rest height
    place_row = int(np.flatnonzero(obj_obs & (frames == 825))[0])
    place_pose = obj[place_row].copy()    # depth-anchored observed place pose
    place_pose[2, 3] = rest_z
    # ride reference: source hand motion the flask follows (F621/F699 anchors agree
    # with origin ≈ pad_z − centre_z within anchor noise)
    ride_ref = 585
    lift_span = (571, 585)
    close_row_a = 568                     # pad reaches flask when weight==1 (F566 anchor +2)
    open_row = 822                        # source grip>0.04 evidence rows 822-825
    pinch_q = _grasp_q_for_width(0.0516)  # flask collider width along the closing axis

    def ride_delta(k):
        return pad[k, :3, 3] - pad[fid[ride_ref], :3, 3]

    # rigid carry: the flask translates with the source hand pad and stays
    # upright (a carried flask does not tilt with wrist rotation; the upright
    # orientation also keeps the mesh-centre alignment exact on every row).
    # origin offset = the grasp anchor: centre at pad-local (frontal_x, 0, 0)
    # with the upright rotation, i.e. origin = pad_t + R_grasp @ (0.06,0,-centre_z).
    grasp_pad = grasp_aligned_pad(seat_pose, center_offset=centre_off)
    T_pad_grasp = np.linalg.solve(grasp_pad, seat_pose)
    _anchor_off = grasp_pad[:3, :3] @ T_pad_grasp[:3, 3]

    def carried(k):
        m = seat_pose.copy()
        m[:3, :3] = seat_pose[:3, :3]  # upright
        m[:3, 3] = pad[k, :3, 3] + _anchor_off
        return m

    # -- window A objects (grasp_lift 560..640) --------------------------------
    # start at F560: the frozen baseline pad clears the bench slab at F558 and
    # slows down there; earlier starts drag the entry extension into the source
    # hand track's fast-rise rows (F541-556) where even the frozen trajectory
    # exceeds the 50 mm/row seam gate. The F541-557 sub-bench dip stays frozen
    # (source hand-track artifact, ~3 slab-crossing collision frames, documented).
    a_first, a_last = 560, 640
    rows_a = np.arange(a_first, a_last + 1)
    n_a = len(rows_a)
    obj_a = np.zeros((n_a, 4, 4))
    lift_end_pose = carried(fid[585])
    for j, f in enumerate(rows_a):
        if f <= 570:
            obj_a[j] = seat_pose
        elif f <= 585:
            t = smoothstep((f - lift_span[0]) / (lift_span[1] - lift_span[0]))
            m = seat_pose.copy()
            relR = Rotation.from_matrix(seat_pose[:3, :3].T @ lift_end_pose[:3, :3])
            m[:3, :3] = seat_pose[:3, :3] @ Rotation.from_rotvec(t * relR.as_rotvec()).as_matrix()
            m[:3, 3] = seat_pose[:3, 3] + t * (lift_end_pose[:3, 3] - seat_pose[:3, 3])
            obj_a[j] = m
        else:
            obj_a[j] = carried(fid[int(f)])
    grip_a = np.array([[GRIP_MAX if f < close_row_a else pinch_q] * 2 for f in rows_a])

    # -- window B objects (carry+place_release 641..840) -----------------------
    # Window B starts at 641 so it is CONTIGUOUS with window A (640/641): the
    # shared provenance makes them one corridor, so there is no second entry
    # seam and the carry rows (641-799) carry the pad-attached flask instead of
    # the frozen fill's floating track.
    b_first, b_last = 641, 840
    rows_b = np.arange(b_first, b_last + 1)
    n_b = len(rows_b)
    obj_b = np.zeros((n_b, 4, 4))
    # carried pose rides the source hand; vertical clamps at the bench once the
    # hand descends past the seated height (load transfers to the bench).  The
    # horizontal ride is step-clamped at 20 mm/row: the source hand track jumps
    # ~110 mm in one row inside the unobserved tail (F811) and a rigid flask
    # cannot teleport — the clamped flask waits while the pad (aligned to it)
    # holds position.
    _ride_step_cap = 0.020
    prev_xy = None
    for j, f in enumerate(rows_b):
        m = carried(fid[int(f)])
        if m[2, 3] < rest_z:
            m[2, 3] = rest_z
        if prev_xy is not None and f < 805:
            d = m[:2, 3] - prev_xy
            n = float(np.linalg.norm(d))
            if n > _ride_step_cap:
                m[:2, 3] = prev_xy + d * (_ride_step_cap / n)
        obj_b[j] = m
        prev_xy = m[:2, 3].copy()
    # blend carried pose -> observed place pose over the final descent (805..821)
    b0, b1 = 805, 821
    for j, f in enumerate(rows_b):
        if b0 <= f <= b1:
            t = smoothstep((f - b0) / (b1 - b0))
            m = obj_b[j].copy()
            # slerp rotation + lerp translation from the carried pose to place
            from_r = obj_b[b0 - b_first][:3, :3]
            relR = Rotation.from_matrix(from_r.T @ place_pose[:3, :3])
            m[:3, :3] = from_r @ Rotation.from_rotvec(t * relR.as_rotvec()).as_matrix()
            from_t = obj_b[b0 - b_first][:3, 3]
            m[:3, 3] = from_t + t * (place_pose[:3, 3] - from_t)
            if m[2, 3] < rest_z:
                m[2, 3] = rest_z
            obj_b[j] = m
        elif f > b1:
            obj_b[j] = place_pose
    grip_b = np.array([[pinch_q if f < open_row else GRIP_MAX] * 2 for f in rows_b])

    # sanity: continuous objects, seated endpoints, ride matches depth anchors
    checks = {}
    checks["A_seated_end"] = bool(abs(obj_a[570 - a_first, 2, 3] - rest_z) < 1e-9)
    checks["A_rise_total_mm"] = round(float((obj_a[585 - a_first, 2, 3] - rest_z) * 1000), 1)
    for anchor in (621, 699):
        j = anchor - a_first
        if 0 <= j < n_a:
            checks[f"A_anchor_F{anchor}_err_mm"] = round(
                float(np.linalg.norm(obj_a[j, :3, 3] - obj[fid[anchor], :3, 3]) * 1000), 1)
    checks["B_place_end"] = bool(abs(obj_b[-1, 2, 3] - rest_z) < 1e-9)
    j825 = 825 - b_first
    checks["B_F825_vs_observed_mm"] = round(
        float(np.linalg.norm(obj_b[j825, :3, 3] - obj[place_row, :3, 3]) * 1000), 1)
    checks["A_max_obj_step_mm"] = round(float(
        np.linalg.norm(np.diff(obj_a[:, :3, 3], axis=0), axis=1).max() * 1000), 1)
    checks["B_max_obj_step_mm"] = round(float(
        np.linalg.norm(np.diff(obj_b[:, :3, 3], axis=0), axis=1).max() * 1000), 1)

    corr_a = dict(source_frames=rows_a, object_id=np.array(object_id),
                  weight=np.ones(n_a), grip=grip_a, T_world_object=obj_a,
                  T_world_pad=np.array([grasp_aligned_pad(p, center_offset=centre_off)
                                        for p in obj_a]))
    corr_b = dict(source_frames=rows_b, object_id=np.array(object_id),
                  weight=np.ones(n_b), grip=grip_b, T_world_object=obj_b,
                  T_world_pad=np.array([grasp_aligned_pad(p, center_offset=centre_off)
                                        for p in obj_b]))
    # merge requires zero weight on the window boundary rows
    for corr in (corr_a, corr_b):
        corr["weight"][0] = 0.0
        corr["weight"][-1] = 0.0
    np.savez_compressed(inputs / "grasp_lift.npz", **corr_a)
    np.savez_compressed(inputs / "place_release.npz", **corr_b)
    shutil.copy2(R3 / "ep4/world_registration.json", inputs / "world_registration.json")

    old = json.loads((R4 / "ep4/agile_windows.json").read_text())
    # round6 exit-tail fix: the round5 place_release corridor's terminal anchor is
    # F825, so the corridor exit ramp (weight 1 -> 0 over F826..840) blends the pad
    # back toward the frozen baseline whose post-F827 tail dives to z=0.5624 (below
    # the bench top 0.7243).  Making F840 the terminal contact anchor keeps the
    # corridor weight == 1 through F840 and the pad holds the place hover frame
    # (pad_z = rest 0.72434 + mesh centre_z 0.03325 = 0.7576) — "pad 保持在落座位
    # 上方悬停至 F840, 不随基线 junk 下潜".  Max interior pad step stays 46.5 mm
    # <= the shared 50 mm seam gate (verified on the merged pair).
    place_release_evidence = ([805, 822, 825] if not round6 else [805, 822, 825, 840])
    win = {
        "windows": [
            {"window_id": "grasp_lift", "object_id": object_id, "hand_side": "right",
             "first_frame": a_first, "last_frame": a_last,
             "contact_evidence_frames": [560, 568, 620],
             "source_evidence": (
                 "round5 rebuild from measured evidence: bench rest height = A04 drop-test "
                 f"rest_origin_z {rest_z:.5f} (flask_foot_support_probe.json depth plane agrees); "
                 "mesh centre offset from visual mesh bounds (origin on bottom face); close row "
                 "568 = pad reaches flask when corridor weight==1; lift follows the source hand "
                 "rise (pad z F585-0.033) and matches the F621 depth anchor within noise; grip "
                 "closes onto the collider width (corridor_seam._grasp_q_for_width)."),
             "correction": "grasp_lift.npz", "correction_sha256": h256(inputs / "grasp_lift.npz"),
             "native_aligned": "__geometric__", "native_sha256": {},
             "generator": "unified_geometric_grasp", "generator_version": "round5_seated_grasp_v1",
             "approach_from_observed_pad": True},
            {"window_id": "place_release", "object_id": object_id, "hand_side": "right",
             "first_frame": b_first, "last_frame": b_last,
             "contact_evidence_frames": place_release_evidence,
             "source_evidence": (
                 "round5 rebuild: carried flask follows the source hand ride; touches the bench "
                 "when pad_z - centre_z reaches rest (row ~800, load transfers before open); grip "
                 "opens at the source evidence rows F822-825 (grip>0.04); place pose = the F825 "
                 "depth-anchored observed object row with z pinned to the drop-test rest height; "
                 "round6: terminal corridor anchor is F840 so the pad holds the place hover frame "
                 "through F840 instead of diving with the frozen post-F827 baseline tail junk."),
             "correction": "place_release.npz", "correction_sha256": h256(inputs / "place_release.npz"),
             "native_aligned": "__geometric__", "native_sha256": {},
             "generator": "unified_geometric_grasp", "generator_version": "round5_seated_grasp_v1",
             "approach_from_observed_pad": True},
        ],
        "no_contact_optimization_reason": None,
        "source_video_sha256": old["source_video_sha256"],
        "stage0_sha256": h256(trace_path),
        "template_pair_sha256": old["template_pair_sha256"],
        "world_registration_evidence": "world_registration.json",
        "world_registration_sha256": old["world_registration_sha256"],
        "stage0_base_yaw_convention": old.get("stage0_base_yaw_convention", "world"),
        "round5_note": ("Rebuilt from measured evidence (A04 drop test + depth anchors + source "
                        "grip events) on the round4 first-pass frozen Stage 0; see PLAN.md S3."),
    }
    if round6:
        win["round6_note"] = (
            "ep4 place_release exit fixed (round6): F840 is now the terminal corridor contact "
            "anchor so the pad hovers above the seated place pose through F840 instead of diving "
            "with the frozen baseline tail junk; corrections byte-identical, stage0/template/"
            "world_registration hashes unchanged from round5.")
    (inputs / "agile_windows.json").write_text(json.dumps(win, indent=2) + "\n")
    print(json.dumps({"ep4": {"stage0_sha256": win["stage0_sha256"], "checks": checks,
                              "inputs": str(inputs)}}, indent=2))
    return inputs / "agile_windows.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round6", action="store_true",
                    help="write round6/<sample>/stage1-r2 (ep4 place_release exit fix)")
    args = ap.parse_args()
    run456 = R5 / "456/stage1-r1"
    run456.mkdir(parents=True, exist_ok=True)
    runep4 = R5 / "ep4/stage1-r1"
    runep4.mkdir(parents=True, exist_ok=True)
    build_456(run456)
    build_ep4(runep4)
    if args.round6:
        from shutil import copytree, rmtree
        r6ep4 = R6 / "ep4/stage1-r2"
        r6ep4.mkdir(parents=True, exist_ok=True)
        build_ep4(r6ep4, round6=True)


if __name__ == "__main__":
    main()
