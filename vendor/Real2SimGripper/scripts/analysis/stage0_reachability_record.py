"""Record the first unreachable pad target on a frozen Stage 0 trace.

Task-5 tool for the round4 Stage 0 freeze: for every frozen input trace, run the
SAME sequential + neutral-fallback wrist IK that scripts/stage0_render.py uses
(it calls scripts/stage0_render.solve_arm with the same robot, joint selection,
limits, seed and neutral), so the residuals here match the rendered
``<stage>_frame_errors.csv`` exactly and the record becomes a checkable,
deterministic solver probe of the frozen target, not of trajectory history.

A row is reported "unreachable" when the best of the two IK trials still leaves
a pad position residual above ``--pos-gate-mm`` (default 30 mm) or a pad
orientation residual above ``--orn-gate-deg`` (default 25 deg).  Those are
report-only gates: the shared free-run smoothing policy has no reachability gate
and never repairs targets (large_range_track.clean_pose_sequence is deliberately
out of this path, see scripts/stage0_smooth.py:21-25).  The record only fixes the
evidence for e.g. ep4's first-unreachable frame so later stages can distinguish
"frozen target is unreachable" from "chassis tracking failed".

Outputs (all written under ``--out``):
- ``reachability_record.json``  machine + human readable record: input trace
  hash, first unreachable source frame, its target pad pose, per-row best
  residual quantiles, the violated constraints and the missing-evidence list
  (fields with no independent 3D annotation on this input).
- ``per_frame.csv``  one row per frame with both trials' residuals, the joint
  limit gaps and the per-frame hand marker (observed / interpolated).

The frozen trace schema is additive-only: this tool only reads the trace and
never writes a new stage0_trace.npz.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/compat"))
sys.path.insert(0, str(ROOT / "pipeline/agent3/stage0"))
import bp14_dual_arm_sim as bp
from cb_large_range_sim import _build_scene, rg
import stage0_render
from stage0_trace import sha256, validate_trace


def _joint_gaps(q, lo, hi):
    """Signed distance of each solved joint to the nearer [lo, hi] bound (deg)."""
    q = np.asarray(q, float)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    gap = np.minimum(q - lo, hi - q)
    return np.degrees(gap)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", required=True, help="frozen stage0_trace.npz")
    ap.add_argument("--out", required=True, help="output directory (…/reachability)")
    ap.add_argument("--label", default="stage0",
                    help="sample label used in the manifest (456 / ep4 / …)")
    ap.add_argument("--pos-gate-mm", type=float, default=30.0,
                    help="pad position residual gate for 'unreachable' (report-only)")
    ap.add_argument("--orn-gate-deg", type=float, default=25.0,
                    help="pad orientation residual gate for 'unreachable' (report-only)")
    a = ap.parse_args()

    with np.load(a.trace, allow_pickle=False) as z:
        t = validate_trace({k: z[k] for k in z.files})
    scene, robot = _build_scene()

    # identical joint set / limits / neutral as scripts/stage0_render.py main()
    joints = robot.get_active_joints()
    names = {j.get_name(): i for i, j in enumerate(joints)}
    arm = [names[f"right_arm_joint{i}"] for i in range(1, 7)]
    torso = [names[f"torso_joint{i}"] for i in range(1, 5)]
    selected = arm + torso
    limits = np.vstack((bp._limits("right"),
                        [joints[i].get_limits()[0] for i in torso]))
    limits[6:, 0] = np.maximum(limits[6:, 0], -.25)
    limits[6:, 1] = np.minimum(limits[6:, 1], .25)
    neutral = np.r_[np.asarray(rg.R1_RIGHT_PARK, dtype=float), np.zeros(4)]

    q = robot.get_qpos()
    q[selected] = neutral
    q[[names[f"left_arm_joint{i}"] for i in range(1, 7)]] = rg.R1_LEFT_START
    q[[names[f"right_gripper_finger_joint{i}"] for i in (1, 2)]] = 0.045
    robot.set_qpos(q)

    n = len(t["src_frames"])
    rows, seed = [], neutral.copy()
    first_bad = None
    for k in range(n):
        # identical per-frame base stance as scripts/stage0_render.py main()
        robot.set_root_pose(stage0_render.base_pose(*map(float, t["base_se2"][k])))
        target = (t["T_world_pad"][k, :3, 3], t["T_world_pad"][k, :3, :3])
        q_sol, pos_m, orn_rad, source = stage0_render.solve_arm(
            robot, selected, target, seed, neutral, limits)
        seed = q_sol.copy()  # same trajectory continuity as the renderer
        pos_mm = float(pos_m * 1000.0)
        orn_deg = float(np.degrees(orn_rad))
        gap_deg = float(_joint_gaps(q_sol[:6], limits[:6, 0], limits[:6, 1]).min())
        unreachable = bool(pos_mm > a.pos_gate_mm or orn_deg > a.orn_gate_deg)
        hand_obs = bool(t["hand_observed"][k])
        row = {"source_frame": int(t["src_frames"][k]),
               "hand_source": "observed" if hand_obs else "interpolated",
               "pad_pos_error_mm": round(pos_mm, 3),
               "pad_orn_error_deg": round(orn_deg, 3),
               "min_joint_gap_deg": round(gap_deg, 3),
               "ik_seed_source": source,
               "unreachable": unreachable}
        rows.append(row)
        if unreachable and first_bad is None:
            first_bad = (k, row)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    pos = np.array([r["pad_pos_error_mm"] for r in rows], float)
    orn = np.array([r["pad_orn_error_deg"] for r in rows], float)
    first_row = None
    target_pos = target_orn = None
    if first_bad is not None:
        k, first_row = first_bad
        T = t["T_world_pad"][k]
        target_pos = T[:3, 3].tolist()
        target_orn = np.degrees(Rotation.from_matrix(T[:3, :3]).as_euler("xyz")).tolist()

    manifest = {
        "schema": "stage0_reachability_v1",
        "label": a.label,
        "input_trace": str(Path(a.trace).resolve()),
        "input_trace_sha256": sha256(a.trace),
        "ik": "sequential + neutral-fallback R1 right-arm limit_aware_resolve "
              "(scripts/stage0_render.solve_arm); seed carries frame-to-frame "
              "continuity exactly like the Stage 0 renderer",
        "gates": {"pos_mm": a.pos_gate_mm, "orn_deg": a.orn_gate_deg,
                  "note": "report-only; the shared smoothing policy has no "
                          "reachability gate and never repairs frozen targets"},
        "n_frames": n,
        "unreachable_rows": int(sum(r["unreachable"] for r in rows)),
        "pad_pos_error_mm": {"median": round(float(np.median(pos)), 3),
                             "p95": round(float(np.quantile(pos, .95)), 3),
                             "max": round(float(pos.max()), 3)},
        "pad_orn_error_deg": {"median": round(float(np.median(orn)), 3),
                              "p95": round(float(np.quantile(orn, .95)), 3),
                              "max": round(float(orn.max()), 3)},
        "first_unreachable": {"source_frame": first_row["source_frame"] if first_row else None,
                              "row": first_row,
                              "target_pad_pos_m": target_pos,
                              "target_pad_orn_euler_deg": target_orn},
        "hand_markers": {"observed": int(t["hand_observed"].sum()),
                         "interpolated": int(t["hand_filled"].sum())},
        "object_markers": {"observed": int(t["object_observed"].sum()),
                           "filled": int(t["object_filled"].sum()),
                           "unavailable": int(t["object_unavailable"].sum())},
        "missing_evidence": ["independent per-frame 3D annotations for hand "
                             "pad and object (no official per-frame 3D GT on this "
                             "input; markers are observed/interpolated as frozen "
                             "upstream)"] if not bool(t["object_observed"].all()) else [],
        "per_frame_csv": str((out / "per_frame.csv").resolve()),
    }
    (out / "reachability_record.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
