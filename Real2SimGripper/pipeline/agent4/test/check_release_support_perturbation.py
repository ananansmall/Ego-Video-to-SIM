"""Test a verified release pose at nominal height and one vertical perturbation."""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.agent1.test.checks.check_object_support import trial
from pipeline.validate_mobile_suite import digest, geometry_files, verify_geometry


def check(package, evidence, config, drop_mm):
    if not np.isfinite(drop_mm) or drop_mm <= 0:
        raise ValueError("Expected a positive finite vertical perturbation")
    receipt = json.loads((evidence / "compose.identity.json").read_text())["inputs"]
    pair_path = package / "paired_targets.npz"
    geometry_path = package / "geometry.json"
    trace_path = evidence / "multicontact_trace.npz"
    verdict_path = evidence / "verdict.json"
    geometry = json.loads(geometry_path.read_text())
    verdict = json.loads(verdict_path.read_text())
    files = receipt["package"]["files"]
    for path, entry in ((pair_path, files[pair_path.name]), (geometry_path, files[geometry_path.name]),
                        (trace_path, receipt["trace"]), (verdict_path, receipt["verdict"])):
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Compose receipt hash mismatch: {path.name}")
    verify_geometry(package, {name: files[name]["sha256"] for name in geometry_files(geometry)})
    pair_sha = files[pair_path.name]["sha256"]
    if pair_sha != verdict["loaded_pair_sha256"] or verdict["released_rest_verified"] != 1:
        raise ValueError("Expected one verified independent rest from this pair")
    with np.load(trace_path, allow_pickle=False) as trace:
        if trace["loaded_pair_sha256"].item() != pair_sha:
            raise ValueError("Trace used a different pair")
        authorization, = trace["release_event_indices"]
        support = str(trace["support_ids"][authorization])
        source_frame, = verdict["release_event_source_frames"]
        opens = np.flatnonzero(trace["measured_opening"]
                               & (trace["support_ids"] == support)
                               & (trace["source_frames"] == source_frame))
        if opens.size != 1 or opens[0] < authorization:
            raise ValueError("No matching measured opening after support authorization")
        row = int(opens[0])
        pose = trace["actual_object"][row].copy()
    span_mm = json.loads(config.read_text()).get("verification", {}).get("rest_position_span_mm", 5.)
    rows = []
    for offset in (0., drop_mm):
        start = pose.copy()
        start[2, 3] += offset / 1000
        rows.append({"drop_mm": offset, **{
            label: trial(package, geometry, verdict["object_id"], support, start, keep, span_mm / 1000)
            for label, keep in (("retained", True), ("removed", False))
        }})
    return {"pair_sha256": pair_sha, "trace_sha256": receipt["trace"]["sha256"],
            "physics_config_sha256": digest(config),
            "object_id": verdict["object_id"], "support_id": support, "opening_row": row,
            "package_source_frame": source_frame, "rest_span_limit_mm": span_mm, "trials": rows,
            "passed": all(row[k]["passed"] for row in rows for k in ("retained", "removed"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "evidence", "config"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--drop-mm", type=float, default=20.)
    args = parser.parse_args()
    report = check(args.package, args.evidence, args.config, args.drop_mm)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
