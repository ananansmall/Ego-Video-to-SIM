"""Compare release visibility, support and joint-drive onset in two physical replays."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def load(directory, visibility):
    path = directory / "multicontact_trace.npz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    verdict = json.loads((directory / "verdict.json").read_text())
    audit = json.loads((directory / "contact_replay_audit.json").read_text())
    with visibility.open() as reader:
        vis = list(csv.DictReader(reader))
    trace = np.load(path, allow_pickle=False)
    frames = trace["source_frames"]
    if str(trace["loaded_pair_sha256"]) != verdict["loaded_pair_sha256"]:
        raise ValueError("trace and verdict refer to different pairs")
    if not np.array_equal([int(r["execution_frame"]) for r in vis], frames):
        raise ValueError("camera and trace frame axes disagree")
    if {r["trace_sha256"] for r in vis} != {digest}:
        raise ValueError("visibility rows come from another trace")
    rests = {r["release_source_frame"]: r for r in verdict["released_rest_records"]}
    visits = []
    for visit in audit["placements"]:
        first, last = visit["authorize"], visit["measured_open"]
        start = int(np.flatnonzero(frames == first).item())
        if last is None:
            stops = np.flatnonzero(~trace["authorized_release"][start:].astype(bool))
            stop = start + (int(stops[0]) if len(stops) else len(frames)-start)
        else:
            stop = int(np.flatnonzero(frames == last).item()) + 1
        select = np.arange(start, stop)
        visits.append(dict(support=visit["support"], authorize=first, measured_open=last,
                           release_rows=len(select), withdrawal=visit["independent"],
                           object_center_in_view=sum(int(vis[i]["center_in_view"]) for i in select),
                           visible_object_rows=sum(int(vis[i]["visible_object_pixels"]) > 0 for i in select),
                           median_angle_deg=float(np.median([float(vis[i]["bottle_axis_delta_deg"]) for i in select])),
                           rest=rests.get(first)))
    result = dict(pair=verdict["loaded_pair_sha256"], trace=digest, rows=len(frames), placements=visits,
                  regrasp=verdict["regrasp_cycles"], support_collision_rows=verdict["robot_support_collision_frames"],
                  self_collision_rows=verdict["robot_self_collision_frames"], carry=audit["carry"])
    if "coordination_level" in trace:
        active = np.flatnonzero(trace["coordination_level"] > 0)
        result["first_coordination_row"] = int(active[0]) if len(active) else None
        result["coordination_rows"] = len(active)
    return trace, result


def compare(a, av, b, bv):
    ta, baseline = load(a, av)
    tb, candidate = load(b, bv)
    if baseline["pair"] != candidate["pair"]:
        raise ValueError("A/B pair identity mismatch")
    common = min(baseline["rows"], candidate["rows"])
    np.testing.assert_array_equal(ta["source_frames"][:common], tb["source_frames"][:common])
    first = candidate["first_coordination_row"]
    diff = np.linalg.norm(ta["actual_object"][:common,:3,3] - tb["actual_object"][:common,:3,3], axis=1)*1000
    divergent = np.flatnonzero(diff > 1.)
    prefix = min(first if first is not None else common, common)
    result = dict(baseline=baseline, candidate=candidate,
                  first_object_delta_over_1mm=int(divergent[0]) if len(divergent) else None,
                  max_pre_activation_object_delta_mm=float(diff[:prefix].max()) if prefix else None,
                  identical_pre_activation_joints=bool(prefix and np.array_equal(ta["q_actual"][:prefix], tb["q_actual"][:prefix])))
    ta.close()
    tb.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "baseline_visibility", "candidate", "candidate_visibility", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.baseline,args.baseline_visibility,args.candidate,args.candidate_visibility), indent=2, allow_nan=False)+"\n")
