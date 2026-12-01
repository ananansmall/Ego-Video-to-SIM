#!/usr/bin/env python3
"""Chairbottle — build the frozen Stage 0 trace + config for the shared chain.

Chairbottle has NO archived stage0_trace.npz (round3 coverage.json trace:null).
The archived route-b-592 package carries our own 592-row motions; this script
wraps that package into the stage0_trace schema (same contract as the hot3d /
hoi4d prepare_stage0.py) and writes per-field provenance.

The metric cross-workstation registration is NOT re-run here: raw observations
(world_space_res.pth, tracks_0_592, cam_space) and the sim3 solver output
(chairbottle_alignment.npz) are documented in world_registration.json; this
script consumes the already-packaged 592-row pair so the shared chain can run
without regenerating the own-reconstruction alignment.

usage: R1_PY=... python3 prepare_stage0.py --pkg <route-b-592-dir> --out <out-dir> [--base-yaw world|r1_relative]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkg", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base-yaw", default="r1_relative", choices=("world", "r1_relative"))
    a = ap.parse_args()

    # R1 default root yaw is the recorded pi/2 (round3/ep4/world_registration.json
    # r1_default_yaw_rad) — no SAPIEN import needed to keep this a pure-numpy
    # trace builder (same value round3/ep4/prepare_inputs.py:54-56 added).
    import math
    yaw = math.pi / 2.0

    pkg = a.pkg.resolve()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    pair_path = pkg / "paired_targets.npz"
    with np.load(pair_path, allow_pickle=False) as z:
        sf = np.asarray(z["src_frames"], np.int64)
        pad = np.asarray(z["T_world_pad"], float)
        obj = np.asarray(z["T_world_object"], float)
        grip = np.asarray(z["grip"], float)
        video_fps = float(np.asarray(z["video_fps"]).reshape(-1)[0])
        base = np.asarray(z["base_reference_se2"], float)
        object_ids = z["object_ids"]
        states = z["grip_states"] if "grip_states" in z.files else None
    n = len(sf)
    if pad.shape != (n, 4, 4) or obj.shape != (n, 4, 4) or grip.shape != (n, 2) or base.shape != (n, 3):
        raise SystemExit(f"pair shape mismatch from {pair_path}")
    object_id = str(np.unique(object_ids)[0])
    # The package carries no hand/object observation flags; the own-reconstruction
    # world_space_res is not enumerated here, so we conservatively mark every row
    # observed and record the caveat (no per-frame visibility markers).  Object
    # anchors come from the reviewed contact windows in geometry.json:
    #   first_grasp_closure 24-36, wooden release 156-168, regrasp 222-228,
    #   white release 570-576.
    obs_hand = np.ones(n, bool)
    obj_anchors = np.unique(np.concatenate([np.arange(24, 37), np.arange(156, 169),
                                            np.arange(222, 229), np.arange(570, 577)]))
    object_observed = np.isin(sf, obj_anchors)
    object_visible = np.ones(n, bool)
    base_out = base.copy()
    if a.base_yaw == "world":
        base_out = base_out.copy()
        base_out[:, 2] += yaw
    trace = {
        "src_frames": sf,
        "video_fps": np.array(video_fps),
        "playback_fps": np.array(video_fps),
        "base_se2": base_out,
        "T_world_pad": pad,
        "grip": grip,
        "T_world_object": obj,
        "object_visible": object_visible,
        "hand_observed": obs_hand,
        "object_observed": object_observed,
        "object_ids": np.full(n, object_id, dtype="U"),
        "base_yaw_convention": np.array(a.base_yaw),
        "grip_states": states if states is not None else np.zeros(n, dtype=np.int64),
    }
    if states is None:
        trace.pop("grip_states")
    required = ("src_frames", "video_fps", "playback_fps", "base_se2", "T_world_pad",
                "grip", "T_world_object", "object_visible")
    missing = [k for k in required if k not in trace]
    if missing:
        raise SystemExit(f"trace missing {missing}")
    if n < 1 or sf.dtype.kind not in "iu" or (np.diff(sf) <= 0).any():
        raise SystemExit("src_frames must be increasing integers")
    for key, shape in (("base_se2", (n, 3)), ("T_world_pad", (n, 4, 4)), ("grip", (n, 2)),
                       ("T_world_object", (n, 4, 4)), ("object_visible", (n,)),
                       ("hand_observed", (n,)), ("object_observed", (n,))):
        if trace[key].shape != shape:
            raise SystemExit(f"{key} shape {trace[key].shape}, expected {shape}")
    if (np.asarray(grip) < 0).any() or (np.asarray(grip) > 0.05).any():
        raise SystemExit("grip out of [0,0.05] m")

    trace_path = out / "stage0_trace.npz"
    np.savez_compressed(trace_path, **trace)

    geo = json.loads((pkg / "geometry.json").read_text())
    supports = geo["supports"]
    config = {
        "object_mesh": str((pkg / geo["objects"][object_id]["mesh"]).resolve()),
        "object_collision_mesh": str((pkg / geo["objects"][object_id].get("collision_mesh", geo["objects"][object_id]["mesh"])).resolve()),
        "object_label": object_id,
        "scene": {"geometry": str(pkg / "geometry.json"), "supports": list(supports.keys())},
        "gravity": {"note": "metric RAS world; route-b/package own reconstruction already metric",
                    "calibration_reference": "/cto_studio/linzhengan/mano_ws/output/mano/chairbottle/alignment/chairbottle_alignment.npz"},
        "provenance": str(Path(__file__).resolve()),
        "retarget": {
            "pair_npz": str(pair_path),
            "map": {"T_world_pad": "T_world_pad", "grip": "grip",
                    "T_world_object": "T_world_object",
                    "hand_observed": "hand_observed",
                    "object_observed": "object_observed"},
            "object_id": object_id,
            "stride": 1,
        },
        "base": {"base_se2": base_out.tolist()},
    }
    (out / "source_config.json").write_text(json.dumps(config, indent=2) + "\n")

    prov = {
        "T_world_pad": {"source": "own_observation",
                        "note": "HaWoR world-space hand reconstruction (world_space_res.pth / tracks_0_592), sim3-mapped by chairbottle_alignment.npz"},
        "T_world_object": {"source": "own_observation", "note": "reconstructed bottle, same sim3"},
        "grip": {"source": "derived_task", "note": "geometry.contact_refinement target_jaw_gap_max_mm 3.46, grasp_window 24-36"},
        "base_reference_se2": {"source": "derived_fixture", "note": "legacy base yaw contract r1_relative"},
        "hand_observed": {"source": "missing_per_frame_visibility",
                          "note": "raw model_joints exist (tracks_0_592) but not enumerated here; all rows conservatively observed"},
        "object_observed": {"source": "derived_contact_anchors",
                            "note": "reviewed source windows 24-36, 156-168, 222-228, 570-576 (geometry.source_timing_evidence)"},
        "missing": ["verified cross-workstation camera-object registration",
                    "per-frame visibility markers", "official 3D GT other than own reconstruction"],
        "base_yaw_convention": a.base_yaw,
    }
    (out / "stage0_field_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    (out / "package_sha256.json").write_text(json.dumps(
        {"paired_targets.npz": sha256(pair_path), "out_trace": sha256(trace_path),
         "base_yaw_convention": a.base_yaw}, indent=2) + "\n")
    print(json.dumps({"rows": n, "frames": [int(sf[0]), int(sf[-1])], "object_id": object_id,
                      "base_yaw_convention": a.base_yaw, "trace": str(trace_path),
                      "object_anchor_frames": [int(x) for x in obj_anchors]}, indent=2))


if __name__ == "__main__":
    main()
