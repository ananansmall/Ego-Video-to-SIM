#!/usr/bin/env python3
"""Align an r1_multicontact trace to the unified exec_trace schema.

The common entry (run_video_to_r1.sh) and scripts/compat/unified_trajectory_report.py
consume physics traces in the exec_trace schema:
  source_frames, source_time_frames, command_frames, physics_substeps, dt,
  target_pad, actual_pad, target_object, actual_object,
  base_se2, base_se2_target.
The r1_multicontact runtime writes multicontact_trace.npz which lacks
target_pad / target_object / command_frames / dt.  This adapter maps the
multicontact trace onto the exec_trace schema so the same common entry and
unified report can consume either physical backend.

Verified against a physical run executed in this session:
  examples/r1_multicontact/replay_multicontact.py <pair> <out> --speed 0.5
produced /tmp/ep4phys/multicontact_trace.npz with source_time_frames /
commanded_pad / source_pad / actual_pad / target_pair / base_se2 /
base_se2_target / physics_substeps / sim_time_s.  The reference 456
exec_trace.npz (examples/456483158-mobile-grasp/scene_agile/456-physregress.
OIEMlx/physics/exec_trace.npz) confirms the target schema above.

Notes (recorded gaps, not fabricated):
- finger_joint_indices / finger_joint_targets / q_actual layouts differ
  between the two runtimes (the ep4 qpos has 23 columns with a different
  interleaving); the unified report does not read them, so they are not
  copied here.
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path, help="multicontact_trace.npz from replay_multicontact.py")
    ap.add_argument("out", type=Path, help="output exec_trace.npz")
    ap.add_argument("--dt", type=float, default=0.004, help="physics substep (s); r1 scene is 250 Hz")
    args = ap.parse_args()

    with np.load(args.trace, allow_pickle=False) as z:
        out = {k: np.asarray(z[k]) for k in z.files}
    n = len(out["source_frames"])
    if "commanded_pad" in out:
        out["target_pad"] = np.asarray(out["commanded_pad"], float)
    elif "source_pad" in out:
        out["target_pad"] = np.asarray(out["source_pad"], float)
    else:
        raise ValueError("multicontact trace has neither commanded_pad nor source_pad")
    if "target_pair" in out:
        # target_pair = inv(target_pad) @ target_object  =>  target_object = target_pad @ target_pair
        out["target_object"] = np.einsum("nij,njk->nik", out["target_pad"], out["target_pair"])
    else:
        raise ValueError("multicontact trace lacks target_pair; cannot derive target_object")
    if "command_frames" not in out:
        out["command_frames"] = np.arange(n, dtype=np.int64)
    out["dt"] = np.asarray(args.dt, dtype=float)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out} with {len(out)} keys, frames={n}")


if __name__ == "__main__":
    main()
