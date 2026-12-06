"""Check actual mounted-camera cup pixels during continuous lowering and opening."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def check(physics, summary_path, csv_path):
    trace_path = physics / "multicontact_trace.npz"
    digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    with np.load(trace_path, allow_pickle=False) as trace:
        started = np.flatnonzero(trace["carry_lower_started_rows"])
        opening = np.flatnonzero(trace["measured_opening"])
        frames = trace["source_frames"]
        base = trace["base_world_se2"]
        authorization = trace["release_event_indices"]
    if not len(started) or not len(opening) or len(authorization) != 1:
        raise ValueError("Expected one measured lowering and release")
    first, last = int(started[0]), int(opening[0])
    auth, = authorization
    if not first <= auth < last:
        raise ValueError("Unexpected lowering, authorization and opening order")
    with (physics / "head_object_pixels.csv").open() as f:
        rows = list(csv.DictReader(f))
    if (len(rows) != len(frames)
            or {r["trace_sha256"] for r in rows} != {digest}
            or {r["saved_pose_convention"] for r in rows} != {"optical_mount"}):
        raise ValueError("Camera audit is not the actual mounted optical camera from this trace")
    np.testing.assert_array_equal([int(row["execution_frame"]) for row in rows], frames)
    window = rows[first:last + 1]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, ["event", *window[0]])
        writer.writeheader()
        for i, row in enumerate(window, first):
            event = "opening" if i == last else "authorized" if i == auth else "lowering"
            writer.writerow({"event": event, **row})
    counts = np.array([int(row["visible_object_pixels"]) for row in window])
    result = {
        "trace_sha256": digest,
        "lowering_start": int(frames[first]), "release_authorization": int(frames[auth]),
        "measured_opening": int(frames[last]), "lowering_rows_through_opening": len(window),
        "rows_with_cup_pixels": int((counts > 0).sum()), "min_cup_pixels": int(counts.min()),
        "cup_pixels_at_opening": int(counts[-1]), "center_in_view_at_opening": int(window[-1]["center_in_view"]),
        "camera_forward_m_at_opening": float(window[-1]["center_forward_m"]),
        "base_yaw_deg_at_lowering": float(np.rad2deg(base[first, 2])),
        "base_yaw_deg_at_opening": float(np.rad2deg(base[last, 2])),
    }
    summary_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("physics", "summary", "csv"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--require-visible", action="store_true")
    args = parser.parse_args()
    result = check(args.physics, args.summary, args.csv)
    print(json.dumps(result))
    if args.require_visible and result["min_cup_pixels"] <= 0:
        raise SystemExit("At least one lowering/opening row has zero visible cup pixels")
