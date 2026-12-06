"""Compare default, unconditional and mesh-backed physical replays of the same frozen pairs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare_case(default, always, mesh):
    for case in (default, always, mesh):
        result = json.loads((case / "result.json").read_text())
        if result.get("physics_pipeline_exit") != 0:
            raise ValueError(f"incomplete physics pipeline at {case}")
    return compare_physics([case / "execution" / "physics" for case in (default, always, mesh)])


def compare_physics(physics):
    records = []
    arrays = []
    for path in physics:
        verdict = json.loads((path / "verdict.json").read_text())
        gates = verdict["hard_gates"]
        trace = path / "multicontact_trace.npz"
        with np.load(trace, allow_pickle=False) as data:
            if str(data["loaded_pair_sha256"]) != verdict["loaded_pair_sha256"]:
                raise ValueError(f"trace and verdict reference different inputs at {path}")
            arrays.append({k: data[k] for k in ("source_frames", "physics_substeps", "q_actual",
                          "actual_pad", "actual_object", "base_world_se2", "arm_joint_targets",
                          "base_world_se2_target", "executed_grip", "support_impulse_by_name",
                          "authorized_release", "measured_opening", "withdrawal_clear", "regrasp_contact")})
            flagged = data["premature_transport_rows"].astype(bool)
            base_xy = data["base_world_se2"][:, :2]
            measured_steps_mm = 1000 * np.linalg.norm(np.diff(base_xy, axis=0), axis=1)
            flagged_steps_mm = measured_steps_mm[flagged[1:]]
        records.append(dict(pair_sha256=verdict["loaded_pair_sha256"],
                            trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                            execution_rows=verdict["frames"], physics_seconds=verdict["simulation_seconds"],
                            lifted=gates["lift_confirmed"], open_rows=verdict["measured_open_source_frames"],
                            regrasp_cycles=verdict["regrasp_cycles"], rested=verdict["released_rest_verified"],
                            premature_transport_rows=gates["premature_transport_rows"],
                            max_measured_base_step_on_flagged_rows_mm=(
                                float(flagged_steps_mm.max()) if flagged_steps_mm.size else None),
                            robot_support_collision=verdict["robot_support_collision_frames"],
                            self_collision=gates["self_collision_gate_frames"],
                            object_ground=verdict["object_ground_contact_frames"],
                            mechanical_limits=gates["joint_limits_ok"],
                            torso_reference=gates["torso_pitch_within_hard_limits"]))
    if len({r["pair_sha256"] for r in records}) != 1:
        raise ValueError(f"pair mismatch in {physics}")
    selected = "always" if verdict["scene_geometry_correction_applied"] else "default"
    reference = arrays[int(selected == "always")]
    equal = {k: bool(np.array_equal(a, arrays[2][k], equal_nan=True)) for k, a in reference.items()}
    return dict(zip(("default", "always", "mesh"), records), selected=selected, equal=equal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("default", "always", "mesh", "output_json"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    batches = (args.default, args.always, args.mesh)
    names = [set(p.parent.name for p in batch.glob("*/result.json")) for batch in batches]
    expected = [{case["case"] for case in json.loads((batch / "results.json").read_text())} for batch in batches]
    if not names[0] or any(cases != names[0] for cases in names + expected):
        raise ValueError("the batches must be complete and cover the same cases")
    summary = {case: compare_case(*(batch / case for batch in batches)) for case in sorted(names[0])}
    args.output_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not all(all(row["equal"].values()) for row in summary.values()):
        raise SystemExit("measured states or issued commands differ from the selected control")


if __name__ == "__main__":
    main()
