"""Compare a reproduced physical baseline with a frozen trace, frame for frame."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare(reference, replay):
    fields = ("source_frames", "physics_substeps", "base_se2_target", "base_se2",
              "arm_joint_targets", "q_actual", "actual_pad", "actual_object",
              "bilateral_substeps", "held_support_impulse", "authorized_release")
    result = {}
    with np.load(reference) as old, np.load(replay) as new:
        if str(old["loaded_pair_sha256"]) != str(new["loaded_pair_sha256"]):
            raise ValueError("Different execution pairs")
        for field in fields:
            a, b = old[field], new[field]
            n = min(len(a), len(b))
            if a.shape[1:] != b.shape[1:]:
                raise ValueError(f"Incompatible shape for {field}: {a.shape}, {b.shape}")
            eq = (a[:n] == b[:n]) | (np.isnan(a[:n]) & np.isnan(b[:n]))
            changed = np.flatnonzero(~eq.reshape(n, -1).all(axis=1))
            first = int(changed[0]) if changed.size else (n if len(a) != len(b) else None)
            result[field] = {"first_changed_row": first, "identical": first is None}
    return {"trace_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in (reference, replay)],
            "fields": result, "all_identical": all(r["identical"] for r in result.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    report = compare(args.reference, args.replay)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["all_identical"] else 1)
