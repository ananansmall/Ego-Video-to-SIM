
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def read_pair(path):
    with np.load(path, allow_pickle=False) as pack:
        return {k: pack[k] for k in pack.files}


def main():
    parser = argparse.ArgumentParser(description="Check ep5 contact edits against the approved retarget reference.")
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("provenance", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--window", type=int, nargs=2, action="append", required=True)
    args = parser.parse_args()

    reference, candidate, provenance = map(read_pair, (args.reference, args.candidate, args.provenance))
    frames = reference["src_frames"]
    if not (np.array_equal(frames, candidate["src_frames"]) and np.array_equal(frames, provenance["source_frame"])):
        raise ValueError("Reference, candidate and provenance must use the same source frames")

    allowed = np.zeros(len(frames), dtype=bool)
    for first, last in args.window:
        if first >= last or first not in frames or last not in frames:
            raise ValueError(f"Invalid source-frame contact window {(first, last)}")
        allowed |= (frames > first) & (frames < last)
    weight = candidate["contact_blend"]
    if weight.shape != frames.shape or not np.isfinite(weight).all() or not np.all((0 <= weight) & (weight <= 1)):
        raise ValueError("Expected one finite contact weight in [0, 1] per source frame")
    free = ~allowed
    pad_changed = np.any(candidate["T_world_pad"] != reference["T_world_pad"], axis=(1, 2))
    grip_changed = np.any(candidate["grip"] != reference["grip"], axis=1)
    changed = pad_changed | grip_changed
    checks = {
        "weights_zero_outside_contact_windows_and_at_boundaries": bool(np.all(weight[free] == 0)),
        "has_grasp_and_place_corrections": all(
            np.any(changed & (weight > 0) & (frames > a) & (frames < b)) for a, b in args.window),
        "edits_require_nonzero_contact_weight": not np.any(changed & (weight == 0)),
        "retarget_field_matches_reference": np.array_equal(candidate["T_world_pad_retarget"], reference["T_world_pad"]),
        "retarget_grip_field_matches_reference": np.array_equal(candidate["grip_retarget"], reference["grip"]),
        "free_pad_matches_reference": np.array_equal(candidate["T_world_pad"][free], reference["T_world_pad"][free]),
        "free_grip_matches_reference": np.array_equal(candidate["grip"][free], reference["grip"][free]),
        "pad_object_transforms_compose": bool(np.allclose(
            candidate["T_world_pad"] @ candidate["T_pad_object"], candidate["T_world_object"], rtol=0, atol=1e-8)),
    }
    boundary_frames = {f + delta for w in args.window for f in w for delta in (0, 1)}
    report = {
        "scope": "Trajectory package contract only. Geometry, motion limits and PhysX release have separate evidence.",
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
        "provenance_sha256": hashlib.sha256(args.provenance.read_bytes()).hexdigest(),
        "windows_inclusive_zero_weight_endpoints": args.window,
        "free_frames": int(free.sum()),
        "checks": checks,
        "steps": {},
    }
    for name, pair in (("reference", reference), ("candidate", candidate)):
        pad = pair["T_world_pad"]
        dp = np.linalg.norm(np.diff(pad[:, :3, 3], axis=0), axis=1) * 1000
        dr = np.rad2deg(Rotation.from_matrix(pad[:-1, :3, :3].transpose(0, 2, 1) @ pad[1:, :3, :3]).magnitude())
        dq = np.max(np.abs(np.diff(pair["grip"], axis=0)), axis=1) * 1000
        report["steps"][name] = [
            dict(frame=int(f), pad_step_mm=float(dp[i]), pad_turn_deg=float(dr[i]), jaw_command_step_mm=float(dq[i]))
            for i, f in enumerate(frames[1:]) if int(f) in boundary_frames
        ]
    report["pass"] = all(checks.values())
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(0 if report["pass"] else 2)


if __name__ == "__main__":
    main()
