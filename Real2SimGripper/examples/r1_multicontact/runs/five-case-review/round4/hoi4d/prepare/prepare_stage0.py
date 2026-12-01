#!/usr/bin/env python3
"""HOI4D carton — build the frozen Stage 0 trace + config for the shared chain.

Same contract as round4/hot3d/prepare/prepare_stage0.py, for the HOI4D
extended-long package.  The package already carries the composite motion
(humannet hand-derived carry + depth-anchored object + long-tail); this script
only wraps it into the stage0_trace schema that stage0_freeze / merge_pair /
renderer consume, and writes per-field provenance.

IMPORTANT base-yaw convention: the archived hoi4d replay has NO
base_yaw_convention key in the pair, so replay_multicontact treats it as
r1_relative (default).  To preserve that behaviour this prepare writes
base_yaw_convention=r1_relative; if you instead want the world convention you
must first pre-yaw base_se2 by the R1 nominal yaw (+pi/2) exactly like
round3/ep4/prepare_inputs.py:54-56 does.  See world_registration.json
field_provenance.stage0_base_yaw_convention.

usage: R1_PY=... python3 prepare_stage0.py --pkg <extended-long-dir> --out <out-dir> [--base-yaw world|r1_relative]
"""
import argparse
import hashlib
import json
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

    # path to the R1 nominal yaw for world conversion keeps the shared scripts
    # untouched: the +pi/2 constant is the recorded R1 default root yaw
    # (round3/ep4/world_registration.json r1_default_yaw_rad:
    #  1.5707963267948966), same value round3/ep4/prepare_inputs.py:54-56 added.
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
        observed = z["source_wrist_observed"] if "source_wrist_observed" in z.files else None
        support = z["support_ids"] if "support_ids" in z.files else None
    n = len(sf)
    if pad.shape != (n, 4, 4) or obj.shape != (n, 4, 4) or grip.shape != (n, 2) or base.shape != (n, 3):
        raise SystemExit(f"pair shape mismatch from {pair_path}")
    object_id = str(np.unique(object_ids)[0])
    hand_observed = (np.asarray(observed, bool) if observed is not None
                     else np.ones(n, bool))
    # The depth-anchored object track: known anchors F56 and F174; these rows
    # carry the source depth centres (geometry.json provenance).
    object_observed = np.isin(sf, np.array([56, 174]))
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
        "hand_observed": hand_observed,
        "object_observed": object_observed,
        "object_ids": np.full(n, object_id, dtype="U"),
        "base_yaw_convention": np.array(a.base_yaw),
    }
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
    object_mesh = Path(geo["objects"][object_id]["mesh"])
    supports = geo["supports"]
    config = {
        "object_mesh": str(object_mesh),
        "object_label": object_id,
        "scene": {"geometry": str(pkg / "geometry.json"), "supports": list(supports.keys())},
        "gravity": {"note": "metric RAS world; supports measured by source depth (metric_support.json)",
                    "calibration_reference": str(pkg / "geometry.json")},
        "provenance": str(Path(__file__).resolve()),
        "retarget": {
            "pair_npz": str(pair_path),
            "map": {"T_world_pad": "T_world_pad", "grip": "grip",
                    "T_world_object": "T_world_object",
                    "hand_observed": "source_wrist_observed" if observed is not None else "hand_observed",
                    "object_observed": "object_observed"},
            "object_id": object_id,
            "stride": 1,
        },
        "base": {"base_se2": base_out.tolist()},
    }
    (out / "source_config.json").write_text(json.dumps(config, indent=2) + "\n")

    prov = {
        "T_world_pad": {"source": "derived_measurement",
                        "note": "humannet hand tracking / hand-derivatives; interpolated carry between source depth anchors (geometry.json provenance.scope)"},
        "T_world_object": {"source": "derived_depth_anchored",
                           "note": "carton placement from source depth (carton_dims_probe.json 0.0638x0.0571x0.1309 m); orientation inferred, not official"},
        "grip": {"source": "derived_aperture_prior", "note": "aperture prior frames 31..41 (pair_audit.json)"},
        "base_reference_se2": {"source": "derived_fixture", "note": "r1_relative base retained"},
        "hand_observed": {"source": "pair_source_wrist_observed",
                          "note": "269 bool per-frame humannet marker (pair key source_wrist_observed)"},
        "object_observed": {"source": "depth_anchor_frames", "note": "F56 and F174 anchors (geometry.json provenance.source_contact_anchor_frames)"},
        "missing": ["official 3D hand GT", "official 3D object GT", "per-frame six-dof object pose (limited to 2 depth anchors)"],
        "base_yaw_convention": a.base_yaw,
    }
    (out / "stage0_field_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    (out / "package_sha256.json").write_text(json.dumps(
        {"paired_targets.npz": sha256(pair_path), "out_trace": sha256(trace_path),
         "base_yaw_convention": a.base_yaw}, indent=2) + "\n")
    print(json.dumps({"rows": n, "frames": [int(sf[0]), int(sf[-1])], "object_id": object_id,
                      "base_yaw_convention": a.base_yaw, "trace": str(trace_path),
                      "hand_observed_rows": int(hand_observed.sum()),
                      "object_anchor_frames": [56, 174]}, indent=2))


if __name__ == "__main__":
    main()
