"""Read measured and commanded 250 Hz signals from the frozen-path experiment."""
import argparse
from pathlib import Path
import json

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation


def pose_error(actual, target):
    return np.column_stack((
        1000*np.linalg.norm(actual[:, :3, 3]-target[:, :3, 3], axis=1),
        np.rad2deg(Rotation.from_matrix(actual[:, :3, :3] @ target[:, :3, :3].transpose(0,2,1)).magnitude())))


def quantiles(values, axis=0):
    return {"p95": np.quantile(values, .95, axis=axis).tolist(), "max": np.max(values, axis=axis).tolist()}


def read_result(folder, baseline, pair, intervals, geometry):
    trace = np.load(folder/"multicontact_trace.npz", allow_pickle=False)
    samples = np.load(folder/"physical_250hz.npz", allow_pickle=False)
    assert np.array_equal(trace["source_frames"], pair["src_frames"])
    assert np.array_equal(samples["source_frame"], np.repeat(trace["source_frames"], trace["physics_substeps"]))
    row_end = np.cumsum(trace["physics_substeps"])-1
    assert np.array_equal(samples["actual_q"][row_end], trace["q_actual"])
    assert np.array_equal(samples["object_pose"][row_end], trace["actual_object"])
    assert np.allclose(np.diff(samples["time_s"]), .004, rtol=0, atol=2e-15)
    frames = samples["source_frame"]
    source_carry = np.isin(frames, np.concatenate([
        baseline["source_frames"][int(start):int(end)] for start, end, *_ in intervals]))
    margins = np.ones(len(frames), bool)
    margins[:5] = margins[-5:] = False
    parts = {"all": margins, "edited_carry_windows": margins & source_carry}
    names = samples["joint_names"].tolist()
    base_indices = [names.index("planar_joint_"+n) for n in ("x", "y", "yaw")]
    torso_indices = [names.index("torso_joint"+str(n)) for n in (1,2,3)]
    movements = {}
    for v in ("cmd_q", "actual_q"):
        q = samples[v]
        torso = np.cumsum(q[:, torso_indices]*[1,1,-1], axis=1)
        data = np.column_stack([q[:,base_indices[:2]], np.rad2deg(np.unwrap(q[:,base_indices[2]])), np.rad2deg(torso)])
        motions = {}
        for der, key in ((2, "acceleration"), (3, "jerk")):
            sign = savgol_filter(data, 11, 3, deriv=der, delta=.004, axis=0)
            metric = np.column_stack([np.linalg.norm(sign[:,:2], axis=1), np.abs(sign[:,2:])])
            motions[key] = {mode: quantiles(metric[mask]) for mode, mask in parts.items()}
        movements[v] = motions

    raw = samples["contact"]
    carry = np.repeat(baseline["held_plan_right"].astype(bool)
                      & (baseline["support_impulse_by_name"].sum(axis=0) <= 1e-6),
                      trace["physics_substeps"])
    bilateral = raw[:,0] == 2
    baseline_obj_to_pad = np.linalg.inv(baseline["actual_object"]) @ baseline["actual_pad"]
    anchor_frame = np.flatnonzero(baseline["held_plan_right"])[1]
    anchor = baseline_obj_to_pad[anchor_frame]
    actual_obj_to_pad = np.linalg.inv(samples["object_pose"]) @ samples["pad_pose"]
    mask_slip = bilateral & carry
    slip = pose_error(actual_obj_to_pad, np.broadcast_to(anchor, actual_obj_to_pad.shape))
    support_min = trace["physics_substeps"] * .004 * 9.81 * float(geometry.get("release_support_fraction",.5)) \
        * float(next(iter(geometry["objects"].values()))["mass_kg"])
    event_rows = trace["release_event_indices"]
    measured_rows = np.flatnonzero(trace["measured_opening"] & ~np.r_[False, trace["measured_opening"][:-1]])
    withdrawal_rows = np.flatnonzero(trace["withdrawal_clear"])
    support_pass = []
    for row in event_rows:
        span = slice(int(row)-2,int(row)+1)
        assert row >= 2 and np.all(trace["held_support_impulse"][span] >= support_min[span])
        assert np.all(trace["support_collision_substeps"][span] == 0)
        support_pass.append(trace["source_frames"][span].tolist())

    pure = (raw[:,0] == 0) & (raw[:,6] == 0) & (raw[:,1] > 1e-6) & (raw[:,4] == 0)
    only_after = np.flatnonzero(~pure)
    stable_start = int(only_after[-1]+1) if len(only_after) else 0
    if not len(withdrawal_rows):
        stable_start = len(pure)
    stable = samples["object_pose"][stable_start:,:2,3]
    stable_motion = float(np.linalg.norm(stable-stable[:1],axis=1).max()*1000) if len(stable) else None
    ref = pair["T_world_pad"]
    observed = pair["source_wrist_observed"] if "source_wrist_observed" in pair else np.ones(len(ref),bool)
    wrist_error = pose_error(trace["actual_pad"], ref)
    case_z = samples["object_pose"][:,2,3]
    position = samples["object_pose"][:,:3,3]
    target_obj = pair["T_world_object"][-1]
    vertical_axis = int(np.argmax(np.abs(target_obj[2,:3])))
    final_tilt = np.rad2deg(np.arccos(np.clip(abs(samples["object_pose"][-1,2,vertical_axis]),0,1)))
    sim_drift = (np.cumsum(trace["physics_substeps"]) - np.cumsum(baseline["physics_substeps"]))*.004
    source_frames = trace["source_frames"]
    output = dict(
        derivative_columns=["base_xy_m","base_yaw_deg","torso_pitch1_deg","torso_pitch2_deg","torso_pitch3_deg"],
        derivative="250 Hz, common 11-point centered cubic Savitzky–Golay derivatives; exclude first/last five samples",
        motion=movements,
        base_xy_travel_m=float(np.linalg.norm(np.diff(samples["actual_q"][:,base_indices[:2]],axis=0),axis=1).sum()),
        base_yaw_total_sweep_deg=float(np.rad2deg(np.abs(np.diff(np.unwrap(samples["actual_q"][:,base_indices[2]]))).sum())),
        wrist_error_to_pair_mm_deg=quantiles(wrist_error[observed]),
        wrist_error_rows=int(observed.sum()),
        carry_grasp_deviation_mm_deg=quantiles(slip[mask_slip]) if np.any(mask_slip) else None,
        carry_grasp_anchor_source_frame=int(baseline["source_frames"][anchor_frame]),
        carry_without_two_fingers_steps=int(np.sum(carry & ~bilateral)),
        carry_steps=int(carry.sum()), support_evidence_rows=support_pass,
        auth_frames=source_frames[event_rows].tolist(),
        auth_time_s=samples["time_s"][row_end[event_rows]].tolist(),
        measured_open_frames=source_frames[measured_rows].tolist(),
        withdrawal_frames=source_frames[withdrawal_rows].tolist(),
        stabilized_duration_s=float(len(stable)*.004), stable_xy_excursion_mm=stable_motion,
        final_xy_error_mm=float(np.linalg.norm(position[-1,:2]-target_obj[:2,3])*1000),
        final_tilt_deg=float(final_tilt),
        xy_transport_m=float(np.linalg.norm(position[-1,:2]-position[0,:2])),
        peak_lift_over_initial_m=float(case_z.max()-case_z[0]),
        peak_lift_over_seated_z_m=float(case_z.max()-case_z[-1]),
        object_ground_steps=int(raw[:,3].sum()),
        robot_furniture_hit_steps=int(raw[:,2].sum()),
        robot_furniture_hit_rows=int(np.sum(trace["support_collision_substeps"]>0)),
        peak_torso_pitch_deg=np.max(np.abs(np.rad2deg(np.cumsum(
            samples["actual_q"][:,torso_indices]*[1,1,-1],axis=1))),axis=0).tolist(),
        same_base_knots=bool(np.array_equal(trace["base_se2_target"],baseline["base_se2_target"])),
        same_arm_knots=bool(np.array_equal(trace["arm_joint_targets"],baseline["arm_joint_targets"])),
        same_actual_q=bool(np.array_equal(trace["q_actual"],baseline["q_actual"])),
        same_actual_object=bool(np.array_equal(trace["actual_object"],baseline["actual_object"])),
        max_source_time_offset_ms=float(np.max(np.abs(sim_drift))*1000),
        changed_dt_rows=int(np.sum(trace["physics_substeps"] != baseline["physics_substeps"])),
        physics_steps=len(frames), left_pad_task=bool("actual_pad_left" in trace))
    columns = np.column_stack([source_frames, trace["sim_time_s"], wrist_error,
        observed, trace["bilateral_substeps"], trace["held_support_impulse"], support_min,
        trace["authorized_release"], trace["measured_opening"], trace["support_only_substeps"], trace["support_collision_substeps"],
        trace["ground_contact_substeps"], slip[row_end], sim_drift*1000])
    np.savetxt(folder/"measured_frame_deltas.csv", columns, delimiter=",", fmt="%.8g",
               header="source_frame,sim_time_s,right_vs_pair_mm,right_vs_pair_deg,source_wrist_observed,right_double_finger_ticks,"
                      "held_support_impulse_ns,required_support_impulse_ns,release_authorized,measured_open,support_only_ticks,"
                      "robot_furniture_collision_ticks,object_ground_ticks,object_pad_delta_mm,object_pad_delta_deg,time_shift_ms",
               comments="")
    return output


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("package", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("folders", type=Path, nargs="+")
    args = cli.parse_args()
    intervals = np.load(args.folders[1]/"physical_250hz.npz", allow_pickle=False)["retimed_intervals"]
    pair = np.load(args.package/"paired_targets.npz", allow_pickle=False)
    baseline = np.load(args.archive, allow_pickle=False)
    geometry = json.loads((args.package/"geometry.json").read_text())
    results = {folder.name: read_result(folder, baseline, pair, intervals, geometry) for folder in args.folders}
    output=dict(carry_intervals_inclusive=[[int(start),int(end)-1] for start,end,*_ in intervals], results=results)
    args.folders[0].parent.joinpath("summary.json").write_text(json.dumps(output, indent=2)+"\n")
