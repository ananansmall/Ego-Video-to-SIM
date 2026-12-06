"""Screen a target on the actual support before spending time on the robot replay."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from placement_variant import ROOT, digest
from pipeline.agent1.test.checks.check_object_support import trial


def screen(package, evidence):
    start = perf_counter()
    meta = json.loads((package / "augmentation.json").read_text())
    suite = json.loads((ROOT / "configs/mobile/mobile_suite.json").read_text())
    config = json.loads((ROOT / suite["physics_config"]).read_text())
    span = config["verification"].get("rest_position_span_mm", 5.) / 1000
    geom_file = package / "geometry.json"
    trace_file = evidence / "multicontact_trace.npz"
    if (digest(trace_file) != meta["parent_trace_sha256"] or
            digest(geom_file) != meta["parent_geometry_sha256"] or
            digest(package / "paired_targets.npz") != meta["pair_sha256"]):
        raise ValueError("Screen inputs differ from the derived package")
    with np.load(trace_file, allow_pickle=False) as t:
        if str(t["loaded_pair_sha256"]) != meta["parent_pair_sha256"]:
            raise ValueError("Parent trace refers to a different pair")
        auth, = t["release_event_indices"]
        opened = np.flatnonzero(t["measured_opening"][auth:])
        if not len(opened):
            raise ValueError("No measured opening after support authorization")
        row = int(auth + opened[0])
        support = str(t["support_ids"][row])
        if support != meta["support_id"]:
            raise ValueError("Release support differs from the derived target")
        pose = t["actual_object"][row].copy()
        src_frame = int(t["source_frames"][row])
    pose[:3, 3] += meta["shift_world_m"]
    result = trial(package, json.loads(geom_file.read_text()), meta["object_id"], support, pose, True, span)
    return dict(case=meta["case"], parent_trace_sha256=meta["parent_trace_sha256"],
                derived_pair_sha256=meta["pair_sha256"], shift_mm=meta["shift_support_xy_mm"],
                support_id=support, release_source_frame=src_frame,
                tested_world_pose=pose.tolist(), seconds=perf_counter() - start, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("evidence", type=Path)
    args = p.parse_args()
    print(json.dumps(screen(args.package, args.evidence), indent=2, allow_nan=False))
