"""Compare measured pad and rigid-body motion with the original observed hand."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def stats(x):
    return {"p95": float(np.percentile(x,95)), "max": float(np.max(x)), "rows": len(x)}


def audit(package, physics):
    verdict = json.loads((physics/"verdict.json").read_text())
    pair_hash = hashlib.sha256((package/"paired_targets.npz").read_bytes()).hexdigest()
    if verdict["loaded_pair_sha256"] != pair_hash:
        raise ValueError("physics verdict refers to a different execution pair")
    with np.load(package/"observed_hand.npz", allow_pickle=False) as hand, np.load(
            package/"paired_targets.npz", allow_pickle=False) as pair, np.load(
            physics/"multicontact_trace.npz", allow_pickle=False) as trace:
        source_frames = hand["src_frames"]
        np.testing.assert_array_equal(source_frames, trace["source_frames"][:len(source_frames)])
        raw_center = hand["joints_world"][:,:2].mean(axis=1)
        raw_deviation = 1000*np.linalg.norm(trace["actual_pad"][:len(raw_center),:3,3] - raw_center,axis=1)
        generation_change = 1000*np.linalg.norm(pair["T_world_pad"][:,:3,3]-raw_center,axis=1)
        grasp, release = json.loads((package/"geometry.json").read_text())["provenance"]["contact_frames"]
        obj = trace["actual_object"][:,:3,3]
        planar = np.linalg.norm(obj[:,:2] - obj[0,:2], axis=1)*1000
        moved = np.flatnonzero(planar > 2.)
        contact = np.flatnonzero(trace["bilateral_substeps"])
        confirmed = trace["transport_confirmed_rows"]
        progress = trace["carry_reference_source_frames"]
        aligned = confirmed & (progress >= source_frames[0]) & (progress <= source_frames[-1])
        aligned_error = None
        if aligned.any():
            reference = np.column_stack([np.interp(progress[aligned],source_frames,axis)
                                         for axis in raw_center.T])
            aligned_error = stats(1000*np.linalg.norm(
                trace["actual_pad"][aligned,:3,3]-reference, axis=1))
        opened = np.flatnonzero(trace["measured_opening"])
        first_retreat_collision = None
        if len(opened):
            collision = np.flatnonzero((np.arange(len(obj))>opened[0]) & (trace["support_collision_substeps"]>0))
            if len(collision):
                row = collision[0]
                first_retreat_collision = {"source_frame":int(trace["source_frames"][row]),
                    "target_jump_mm":float(1000*np.linalg.norm(np.diff(trace["right_task_pad"][row-1:row+1,:3,3],axis=0))),
                    "object_xy_jump_mm":float(1000*np.linalg.norm(obj[row,:2]-obj[row-1,:2]))}
        layers = verdict["execution_layers"]
        return {
            "pair_sha256": pair_hash,
            "original_hand_samples": len(source_frames),
            "physics_substeps": verdict["physics_substeps"],
            "edited_source_frames": source_frames[generation_change>1e-6].tolist(),
            "edited_reference_translation_mm": stats(generation_change),
            "measured_to_original_hand_midpoint_mm": stats(raw_deviation),
            "grasp_window_measured_to_original_hand_mm": stats(raw_deviation[grasp:grasp+7]),
            "transport_source_window_measured_to_original_hand_mm": stats(raw_deviation[grasp:release]),
            "global_ik_fk_to_its_target_p95_mm": layers["target_to_ik_plan"]["whole_run_p95_mm"],
            "first_object_xy_change_gt_2mm": int(trace["source_frames"][moved[0]]) if len(moved) else None,
            "object_xy_change_at_close_mm": float(planar[grasp]),
            "first_bilateral_source_frame": int(trace["source_frames"][contact[0]]) if len(contact) else None,
            "bilateral_rows": len(contact),
            "peak_actual_lift_mm": float(1000*np.max(obj[:,2]-obj[0,2])),
            "lift_confirmed": verdict["hard_gates"]["lift_confirmed"],
            "confirmed_transport_rows": int(np.count_nonzero(confirmed)),
            "measured_to_original_hand_aligned_carry_mm": aligned_error,
            "first_retreat_collision": first_retreat_collision,
            "observed_final_object_xy_change_mm": float(planar[-1]),
            "support_collisions": verdict["robot_support_collision_frames"],
            "release_authorizations": verdict["release_authorization_source_frames"],
            "measured_open": verdict["measured_open_source_frames"],
            "withdrawal_clear": verdict["withdrawal_clear_source_frames"],
            "released_rest": verdict["released_rest_records"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "physics", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.package,args.physics),indent=2,allow_nan=False)+"\n")
