#!/usr/bin/env python3
"""HOT3D 002078 — build the frozen Stage 0 trace + config for the shared chain.

This is the missing input the round4 handoff needs: round4/hot3d/prepare/
inputs.json declares stage0=null because no frozen Stage 0 trace exists for
clip-002078 (round3 coverage.json trace:null).  This script produces it from the
ARCHIVED v6 package, which already carries the official-annotation-derived
pair (build_hot3d_pair.py: official MANO FK + objects.json -> v6 fixture).

What it does:
  1. Load pair-002078-v6/paired_targets.npz (150 rows, src 0..149) which has
     T_world_pad / T_world_object / grip / base_reference_se2 / object_ids.
  2. Wrap those arrays into a stage0_trace.npz + source_frames mapping that
     scripts/stage0_trace.validate_trace() accepts (adds hand_observed,
     object_visible markers; declares the base yaw convention).
  3. Write a source_config.json consumable by scripts/stage0_trace.py and by
     stage0_render.py --config (object mesh, scene, supports, calibration).
  4. Write the per-field provenance JSON (independent annotation vs derived vs
     missing) next to the trace.

Add-on rule: the shared policy and data flow are untouched; only the sample
assets (this dir) and the outputs under --out are written.  Identity of the
trace is hashed by the pipeline, not by this script.

usage: R1_PY=... python3 prepare_stage0.py --pkg <v6-dir> --out <out-dir>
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
    ap.add_argument("--pkg", required=True, type=Path,
                    help="pair-002078-v6 package directory")
    ap.add_argument("--out", required=True, type=Path,
                    help="output directory (…/stage0-source)")
    a = ap.parse_args()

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
        object_ids = np.asarray(z["object_ids"][0]).item() if z["object_ids"].ndim == 1 else None
    n = len(sf)
    if pad.shape != (n, 4, 4) or obj.shape != (n, 4, 4) or grip.shape != (n, 2) or base.shape != (n, 3):
        raise SystemExit(f"pair shape mismatch from {pair_path}")
    # Markers: the v6 package has no hand/object observation flags; the official
    # per-frame visibility is available only after unpacking the tar (not here).
    # We keep the pair exactly frozen and declare every row hand/object observed
    # as a conservative default, flagging the lack of per-frame visibility.
    hand_observed = np.ones(n, bool)
    object_visible = np.ones(n, bool)
    object_observed = np.ones(n, bool)
    trace = {
        "src_frames": sf,
        "video_fps": np.array(video_fps),
        "playback_fps": np.array(video_fps),   # v6 played back at source fps
        "base_se2": base,
        "T_world_pad": pad,
        "grip": grip,
        "T_world_object": obj,
        "object_visible": object_visible,
        "hand_observed": hand_observed,
        "object_observed": object_observed,
        "object_ids": None,
    }
    trace = {k: v for k, v in trace.items() if v is not None}
    object_ids_str = str(object_ids) if object_ids is not None else "can"
    # merge_pair.from_stage0 compares object_ids (U dtype) against the template,
    # so keep them as unicode on the frame axis.
    trace["object_ids"] = np.full(n, object_ids_str, dtype="U")

    # validate like stage0_trace.validate_trace would on the shared chain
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
    object_mesh = Path(geo["objects"][object_ids_str]["mesh"])
    supports = geo["supports"]
    scene = {
        "geometry": str(pkg / "geometry.json"),
        "asset_dir": None,
        "supports": list(supports.keys()),
    }
    config = {
        "video": None,   # set by run_pipeline --video; kept here for render --config
        "object_mesh": str(object_mesh),
        "object_label": object_ids_str,
        "scene": scene,
        "gravity": {"note": "RAS world in metric units; v6 fixture aligned source gravity to +z",
                    "calibration_reference": str(pkg / "geometry.json")},
        "provenance": str(Path(__file__).resolve()),
        "retarget": {
            "pair_npz": str(pair_path),
            "map": {"T_world_pad": "T_world_pad", "grip": "grip",
                    "T_world_object": "T_world_object",
                    "hand_observed": "hand_observed",
                    "object_observed": "object_observed",
                    "object_visible": "object_visible"},
            "object_id": object_ids_str,
            "stride": 1,
        },
        "base": {"base_se2": base.tolist()},
    }
    (out / "source_config.json").write_text(json.dumps(config, indent=2) + "\n")

    # per-field provenance: independent annotation vs derived vs missing
    prov = {
        "T_world_pad": {"source": "independent_official_annotation",
                        "note": "official MANO FK j0/j4/j8 -> mano_gripper_pose + FINGER_ORIGIN_X, then v6 fixture (build_hot3d_pair.py:120-128)"},
        "T_world_object": {"source": "independent_official_annotation",
                           "note": "official objects.json T_world_from_object per frame, v6 fixture"},
        "grip": {"source": "derived_measured_motion",
                 "note": "task segmentation from object speed / wrist distance (STAT_M=15mm, RELEASE_SPEED=0.05m/s)"},
        "base_reference_se2": {"source": "derived_fixture",
                               "note": "rate-limited follower of smoothed pad line; NOT measured (v6 provenance.base_reference)"},
        "hand_observed": {"source": "missing_per_frame_visibility",
                          "note": "official per-frame visibilities_modeled['214-1'] exists ONLY inside the unextracted tar; this prepare conservatively marks all rows observed"},
        "object_observed": {"source": "missing_per_frame_visibility", "note": "same caveat"},
        "missing": ["per-frame hand/object visibility markers (need tar unpack)",
                    "official independent on-disk copy of objects.json/hands.json (never materialized; only the tar listing is verified here)"],
    }
    (out / "stage0_field_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    (out / "v6_package_sha256.json").write_text(json.dumps(
        {"paired_targets.npz": sha256(pair_path), "out_trace": sha256(trace_path)},
        indent=2) + "\n")
    print(json.dumps({"rows": n, "frames": [int(sf[0]), int(sf[-1])],
                      "object_id": object_ids_str, "trace": str(trace_path)}, indent=2))


if __name__ == "__main__":
    main()
