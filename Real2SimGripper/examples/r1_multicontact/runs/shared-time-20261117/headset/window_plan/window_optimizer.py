#!/usr/bin/env python3
"""Protected overlapping-window smoothing for the saved headset control path."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[6]
TRACE = ROOT / "examples/r1_multicontact/runs/progressive-body-20261117/headset-protected/multicontact_trace.npz"
GEOMETRY = ROOT / "examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2/geometry.json"
OUT = Path(__file__).resolve().parent
GUARD = 3
POSE_POS_TOL_M = 1e-3
POSE_ROT_TOL_RAD = np.deg2rad(.1)
BASE_STEP_M = .025 / np.sqrt(2.)
BASE_YAW_STEP_RAD = np.deg2rad(3.)
JOINT_STEP_RAD = np.deg2rad(10.)
ACCEL_WEIGHT = 1.0
JERK_WEIGHT = .5
REFERENCE_WEIGHT = .05


def spans(mask):
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def transition_rows(mask):
    return sorted({i for start, stop in spans(mask) for i in (start, stop - 1)})


def phase_masks(trace, guard=GUARD):
    frames = np.asarray(trace["source_frames"], dtype=np.int64)
    n = len(frames)
    steps = np.asarray(trace["physics_substeps"], dtype=np.int64)
    bilateral = np.asarray(trace["bilateral_substeps"], dtype=np.int64)
    held = np.asarray(trace["held_plan_right"], dtype=bool)
    seat = np.asarray(trace["seat_hold_rows"], dtype=bool)
    release = np.asarray(trace["authorized_release"], dtype=bool)
    opening = np.asarray(trace["measured_opening"], dtype=bool)
    if any(x.shape != (n,) for x in (steps, bilateral, held, seat, release, opening)):
        raise ValueError("phase evidence arrays must align with source_frames")
    contact = bilateral >= np.ceil(.6 * steps)
    active = held & contact
    if not active.any():
        raise ValueError("saved held plan has no aligned bilateral-contact carry rows")
    protected = seat.copy()
    relevant = {
        "contact": contact,
        "active_carry": active,
        "seat_hold": seat,
        "authorized_release": release,
        "measured_opening": opening,
    }
    knots = {}
    all_events = set()
    for name, mask in relevant.items():
        rows = transition_rows(mask)
        knots[name] = [int(frames[i]) for i in rows]
        all_events.update(rows)
    for i in all_events:
        protected[max(0, i - guard):min(n, i + guard + 1)] = True
    acquire = spans(contact)
    carry_spans = spans(active)
    seat_spans = spans(seat)
    release_spans = spans(release)
    knots["acquire_start"] = int(frames[acquire[0][0]]) if acquire else None
    knots["carry_start"] = int(frames[carry_spans[0][0]]) if carry_spans else None
    knots["seat_start"] = int(frames[seat_spans[0][0]]) if seat_spans else None
    knots["release_start"] = int(frames[release_spans[0][0]]) if release_spans else None
    return {
        "contact_mask": contact,
        "active_carry_mask": active,
        "seat_hold_mask": seat,
        "protected_transition_mask": protected,
        "optimized_mask": active & ~protected,
        "event_rows": sorted(all_events),
        "knots": knots,
        "spans": {name: [[int(frames[s]), int(frames[e - 1])] for s, e in spans(mask)]
                  for name, mask in relevant.items()},
    }


def overlapping_windows(mask, window_size, overlap=None):
    mask = np.asarray(mask, dtype=bool)
    if window_size < 1:
        raise ValueError("window_size must be positive")
    overlap = window_size // 2 if overlap is None else int(overlap)
    if not 0 <= overlap < window_size:
        raise ValueError("overlap must be in [0, window_size)")
    stride = window_size - overlap
    result = []
    for start, stop in spans(mask):
        width = min(window_size, stop - start)
        if width <= 0:
            continue
        last = max(start, stop - width)
        starts = list(range(start, last + 1, stride))
        if not starts or starts[-1] != last:
            starts.append(last)
        result.extend((s, min(stop, s + width)) for s in starts)
    return result


def pose_error(target, current):
    dp = target[:3, 3] - current[:3, 3]
    dr = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()
    return np.r_[dp, dr]


def controls_fk(robot, se2_pose, fk_pad, control, indices):
    robot.set_root_pose(se2_pose(*control[:3]))
    p, r = fk_pad(robot, "right", indices, control[3:])
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, p
    return out


def control_jacobian(robot, se2_pose, fk_pad, control, indices, eps=1e-4):
    base = controls_fk(robot, se2_pose, fk_pad, control, indices)
    jac = np.empty((6, len(control)))
    for j in range(len(control)):
        plus, minus = control.copy(), control.copy()
        plus[j] += eps
        minus[j] -= eps
        p = controls_fk(robot, se2_pose, fk_pad, plus, indices)
        m = controls_fk(robot, se2_pose, fk_pad, minus, indices)
        jac[:3, j] = (p[:3, 3] - m[:3, 3]) / (2 * eps)
        jac[3:, j] = Rotation.from_matrix(p[:3, :3] @ m[:3, :3].T).as_rotvec() / (2 * eps)
    return base, jac


def nullspace_and_inverse(jac):
    u, singular, vh = np.linalg.svd(jac, full_matrices=True)
    rank = int(np.sum(singular > max(singular[0] * 1e-7, 1e-9)))
    inverse = (vh[:rank].T / singular[:rank]) @ u[:, :rank].T
    return vh[rank:].T, inverse, rank


def smooth_cost(values, scale, start, stop):
    segment = values[start:stop]
    accel = np.diff(segment, n=2, axis=0) / scale
    jerk = np.diff(segment, n=3, axis=0) / scale
    return float(np.sum(accel * accel) + JERK_WEIGHT ** 2 * np.sum(jerk * jerk))


def solve_window(current, baseline, fk_target, free_mask, start, stop, guard,
                 step_scale, robot, se2_pose, fk_pad, indices):
    variable_rows = np.arange(start + guard, stop - guard, dtype=int)
    variable_rows = variable_rows[free_mask[variable_rows]]
    if not len(variable_rows):
        return current, {"accepted": False, "reason": "no editable rows"}
    base = current.copy()
    bases, nulls, ranks, offsets = {}, {}, {}, {}
    cursor = 0
    for row in variable_rows:
        pose, jac = control_jacobian(robot, se2_pose, fk_pad, current[row], indices)
        error = pose_error(fk_target[row], pose)
        null, inverse, rank = nullspace_and_inverse(jac)
        correction = inverse @ error
        base[row] += correction
        bases[row], nulls[row], ranks[row] = base[row].copy(), null, rank
        offsets[row] = slice(cursor, cursor + null.shape[1])
        cursor += null.shape[1]
    if cursor == 0:
        return current, {"accepted": False, "reason": "no FK nullspace"}
    width = stop - start
    accel_count = max(0, width - 2) * current.shape[1]
    jerk_count = max(0, width - 3) * current.shape[1]
    ref_count = len(variable_rows) * current.shape[1]
    matrix = np.zeros((accel_count + jerk_count + ref_count, cursor))
    rhs = np.zeros(matrix.shape[0])
    scale = step_scale.copy()
    scale[2] = max(scale[2], np.deg2rad(1.))
    scale[3:] = np.maximum(scale[3:], np.deg2rad(5.))
    row_offset = 0
    for center in range(start + 1, stop - 1):
        target_row = row_offset + np.arange(current.shape[1])
        value = (base[center + 1] - 2 * base[center] + base[center - 1]) / scale
        rhs[target_row] = -ACCEL_WEIGHT * value
        for sample, coefficient in ((center - 1, 1.), (center, -2.), (center + 1, 1.)):
            if sample in offsets:
                matrix[np.ix_(target_row, np.arange(offsets[sample].start, offsets[sample].stop))] += (
                    ACCEL_WEIGHT * coefficient * nulls[sample] / scale[:, None])
        row_offset += current.shape[1]
    for first in range(start, stop - 3):
        target_row = row_offset + np.arange(current.shape[1])
        value = (base[first + 3] - 3 * base[first + 2] + 3 * base[first + 1] - base[first]) / scale
        rhs[target_row] = -JERK_WEIGHT * value
        for sample, coefficient in ((first, -1.), (first + 1, 3.), (first + 2, -3.), (first + 3, 1.)):
            if sample in offsets:
                matrix[np.ix_(target_row, np.arange(offsets[sample].start, offsets[sample].stop))] += (
                    JERK_WEIGHT * coefficient * nulls[sample] / scale[:, None])
        row_offset += current.shape[1]
    for sample in variable_rows:
        target_row = row_offset + np.arange(current.shape[1])
        value = (base[sample] - baseline[sample]) / step_scale
        rhs[target_row] = -REFERENCE_WEIGHT * value
        matrix[np.ix_(target_row, np.arange(offsets[sample].start, offsets[sample].stop))] = (
            REFERENCE_WEIGHT * nulls[sample] / step_scale[:, None])
        row_offset += current.shape[1]
    solution, *_ = np.linalg.lstsq(matrix, rhs, rcond=1e-9)
    proposed = base.copy()
    for sample in variable_rows:
        proposed[sample] += nulls[sample] @ solution[offsets[sample]]
    delta = proposed[variable_rows] - baseline[variable_rows]
    if np.any(np.abs(delta) > step_scale[None, :] + 1e-8):
        return current, {"accepted": False, "reason": "trust region exceeded"}
    for sample in variable_rows:
        for _ in range(4):
            pose = controls_fk(robot, se2_pose, fk_pad, proposed[sample], indices)
            error = pose_error(fk_target[sample], pose)
            if np.linalg.norm(error[:3]) <= POSE_POS_TOL_M and np.linalg.norm(error[3:]) <= POSE_ROT_TOL_RAD:
                break
            _, jac = control_jacobian(robot, se2_pose, fk_pad, proposed[sample], indices)
            _, inverse, _ = nullspace_and_inverse(jac)
            correction = inverse @ error
            proposed[sample] += correction
            if np.any(np.abs(proposed[sample] - baseline[sample]) > step_scale + 1e-8):
                return current, {"accepted": False, "reason": "FK projection exceeded trust region"}
    before = smooth_cost(current, scale, start, stop)
    after = smooth_cost(proposed, scale, start, stop)
    if after >= before - 1e-10:
        return current, {"accepted": False, "reason": "no local accel/jerk reduction",
                         "cost_before": before, "cost_after": after}
    return proposed, {
        "accepted": True,
        "variable_rows": variable_rows.tolist(),
        "rank_min": min(ranks.values()),
        "nullity_min": min(x.shape[1] for x in nulls.values()),
        "cost_before": before,
        "cost_after": after,
        "fk_projection": True,
    }


def event_q_derivatives_unchanged(candidate, baseline, event_rows, guard=GUARD):
    candidate_q, baseline_q = candidate[:, 3:], baseline[:, 3:]
    if not np.array_equal(candidate_q, baseline_q):
        velocity_c, velocity_b = np.diff(candidate_q, axis=0), np.diff(baseline_q, axis=0)
        accel_c, accel_b = np.diff(candidate_q, n=2, axis=0), np.diff(baseline_q, n=2, axis=0)
        for row in event_rows:
            v0, v1 = max(0, row - guard + 1), min(len(candidate_q) - 2, row + guard - 2)
            a0, a1 = max(0, row - guard + 1), min(len(candidate_q) - 3, row + guard - 3)
            if not np.array_equal(velocity_c[v0:v1 + 1], velocity_b[v0:v1 + 1]):
                return False
            if not np.array_equal(accel_c[a0:a1 + 1], accel_b[a0:a1 + 1]):
                return False
    return True


def pose_summary(fk, target, mask):
    rows = np.flatnonzero(mask)
    if not len(rows):
        return {"count": 0, "position_mm_p95": 0., "position_mm_max": 0.,
                "orientation_deg_p95": 0., "orientation_deg_max": 0.}
    pos = np.linalg.norm(fk[rows, :3, 3] - target[rows, :3, 3], axis=1) * 1000.
    ori = np.rad2deg(Rotation.from_matrix(
        fk[rows, :3, :3] @ np.transpose(target[rows, :3, :3], (0, 2, 1))).magnitude())
    return {"count": int(len(rows)), "position_mm_p95": float(np.percentile(pos, 95)),
            "position_mm_max": float(pos.max()), "orientation_deg_p95": float(np.percentile(ori, 95)),
            "orientation_deg_max": float(ori.max())}


def make_fk_targets(base, joints, indices):
    sys.path.insert(0, str(ROOT / "scripts"))
    from cb_large_range_sim import _build_scene, bp
    scene, robot = _build_scene(planar_base=True)
    target = np.empty((len(base), 4, 4))
    for i, control in enumerate(np.column_stack((base, joints))):
        target[i] = controls_fk(robot, bp.se2_pose, bp._gripper_pad_fk, control, indices)
    return scene, robot, bp.se2_pose, bp._gripper_pad_fk, target


def limit_report(base, joints, joint_limits, geometry):
    pitch_limit = np.asarray(geometry.get("torso_pitch_limit_deg", [12., 16., 18.]), dtype=float)
    margin = np.asarray(geometry.get("torso_pitch_tracking_margin_deg", [3., 5., 5.]), dtype=float)
    if pitch_limit.shape != (3,) or margin.shape != (3,):
        raise ValueError("torso pitch limit arrays must contain three values")
    pitch_bound = np.deg2rad(pitch_limit)
    soft_pitch_bound = np.deg2rad(pitch_limit - margin)
    pitch = np.cumsum(joints[:, 6:9] * np.array([1., 1., -1.]), axis=1)
    max_pitch = np.rad2deg(np.max(np.abs(pitch), axis=0))
    soft_excess = np.maximum(0., max_pitch - (pitch_limit - margin))
    dbase = np.diff(base, axis=0)
    djoint = np.diff(joints, axis=0)
    checks = {
        "joint_position_limits": bool(np.all(joints >= joint_limits[:, 0] - 1e-8)
                                      and np.all(joints <= joint_limits[:, 1] + 1e-8)),
        "torso_pitch_hard_limits": bool(np.all(np.abs(pitch) <= pitch_bound[None, :] + 1e-8)),
        "torso_pitch_soft_margin": bool(np.all(np.abs(pitch) <= soft_pitch_bound[None, :] + 1e-8)),
        "soft_margin_excess_deg": soft_excess.tolist(),
        "base_xy_step": bool(np.max(np.abs(dbase[:, :2])) <= BASE_STEP_M + 1e-8),
        "base_yaw_step": bool(np.max(np.abs(dbase[:, 2])) <= BASE_YAW_STEP_RAD + 1e-8),
        "arm_torso_step": bool(np.max(np.abs(djoint)) <= JOINT_STEP_RAD + 1e-8),
        "max_base_xy_step_m": float(np.max(np.abs(dbase[:, :2]))),
        "max_base_yaw_step_deg": float(np.rad2deg(np.max(np.abs(dbase[:, 2])))),
        "max_joint_step_deg": float(np.rad2deg(np.max(np.abs(djoint)))),
        "max_abs_torso_pitch_deg": max_pitch.tolist(),
        "torso_pitch_hard_bound_deg": pitch_limit.tolist(),
        "torso_pitch_soft_bound_deg": (pitch_limit - margin).tolist(),
    }
    checks["all_pass"] = all(checks[k] for k in (
        "joint_position_limits", "torso_pitch_hard_limits", "base_xy_step",
        "base_yaw_step", "arm_torso_step"))
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, default=TRACE)
    parser.add_argument("--geometry", type=Path, default=GEOMETRY)
    parser.add_argument("--output", type=Path, default=OUT / "corrected_controls.npz")
    parser.add_argument("--report", type=Path, default=OUT / "window_plan_report.json")
    parser.add_argument("--window-seconds", type=float, default=1.)
    args = parser.parse_args()
    trace = np.load(args.trace, allow_pickle=False)
    required = ("source_frames", "base_se2_target", "arm_joint_targets", "commanded_pad",
                "executed_grip", "arm_joint_indices", "physics_substeps",
                "bilateral_substeps", "held_plan_right", "seat_hold_rows",
                "authorized_release", "measured_opening")
    missing = [key for key in required if key not in trace]
    if missing:
        raise ValueError("trace missing required fields: " + ", ".join(missing))
    frames = np.asarray(trace["source_frames"], dtype=np.int64)
    baseline_base = np.asarray(trace["base_se2_target"], dtype=float)
    baseline_joints = np.asarray(trace["arm_joint_targets"], dtype=float)
    if (baseline_base.shape != (len(frames), 3) or baseline_joints.shape != (len(frames), 10)
            or not np.isfinite(baseline_base).all() or not np.isfinite(baseline_joints).all()
            or not np.all(np.diff(frames) > 0)):
        raise ValueError("trace controls need finite aligned [N,3] base and [N,10] arm/torso arrays")
    masks = phase_masks(trace)
    source_control = np.column_stack((baseline_base, baseline_joints))
    scene, robot, se2_pose, fk_pad, fk_target = make_fk_targets(
        baseline_base, baseline_joints, np.asarray(trace["arm_joint_indices"], dtype=int))
    active = masks["active_carry_mask"]
    free = masks["optimized_mask"]
    controls = source_control.copy()
    joints = robot.get_active_joints()
    joint_indices = np.asarray(trace["arm_joint_indices"], dtype=int)
    joint_limits = np.asarray([np.asarray(joints[i].get_limits(), dtype=float)[0]
                               for i in joint_indices])
    geometry = json.loads(args.geometry.read_text())
    step_scale = np.r_[BASE_STEP_M, BASE_STEP_M, BASE_YAW_STEP_RAD,
                       np.full(10, JOINT_STEP_RAD)]
    window_size = max(2 * GUARD + 4, int(round(args.window_seconds * float(np.asarray(trace["source_fps"]).reshape(-1)[0]))))
    windows = overlapping_windows(free, window_size)
    window_reports = []
    for start, stop in windows:
        controls, report = solve_window(
            controls, source_control, fk_target, free, start, stop, GUARD,
            step_scale, robot, se2_pose, fk_pad, joint_indices)
        report.update(start_source_frame=int(frames[start]), end_source_frame=int(frames[stop - 1]),
                      midpoint_source_frame=int(frames[(start + stop - 1) // 2]))
        if "variable_rows" in report:
            midpoint = (start + stop - 1) // 2
            pose = controls_fk(robot, se2_pose, fk_pad, controls[midpoint], joint_indices)
            err = pose_error(fk_target[midpoint], pose)
            report["midpoint_fk_position_mm"] = float(np.linalg.norm(err[:3]) * 1000.)
            report["midpoint_fk_orientation_deg"] = float(np.rad2deg(np.linalg.norm(err[3:])))
        window_reports.append(report)
    base, arm = controls[:, :3], controls[:, 3:]
    candidate_fk = np.empty_like(fk_target)
    for i, control in enumerate(controls):
        candidate_fk[i] = controls_fk(robot, se2_pose, fk_pad, control, joint_indices)
    fk_metrics = pose_summary(candidate_fk, fk_target, active)
    for item, (start, stop) in zip(window_reports, windows):
        midpoint = (start + stop - 1) // 2
        err = pose_error(fk_target[midpoint], candidate_fk[midpoint])
        item["midpoint_fk_position_mm"] = float(np.linalg.norm(err[:3]) * 1000.)
        item["midpoint_fk_orientation_deg"] = float(np.rad2deg(np.linalg.norm(err[3:])))
        item["midpoint_control_changed"] = not np.array_equal(controls[midpoint], source_control[midpoint])
    baseline_limits = limit_report(baseline_base, baseline_joints, joint_limits, geometry)
    attempted_limits = limit_report(base, arm, joint_limits, geometry)
    limits = attempted_limits
    if fk_metrics["position_mm_max"] > POSE_POS_TOL_M * 1000. + 1e-6:
        controls = source_control.copy()
        base, arm = controls[:, :3], controls[:, 3:]
        candidate_fk = fk_target.copy()
        fk_metrics = pose_summary(candidate_fk, fk_target, active)
        rejected = "active-carry FK tolerance failed; returned baseline controls"
    elif fk_metrics["orientation_deg_max"] > np.rad2deg(POSE_ROT_TOL_RAD) + 1e-6:
        controls = source_control.copy()
        base, arm = controls[:, :3], controls[:, 3:]
        candidate_fk = fk_target.copy()
        fk_metrics = pose_summary(candidate_fk, fk_target, active)
        rejected = "active-carry FK tolerance failed; returned baseline controls"
    elif not attempted_limits["all_pass"]:
        controls = source_control.copy()
        base, arm = controls[:, :3], controls[:, 3:]
        candidate_fk = fk_target.copy()
        fk_metrics = pose_summary(candidate_fk, fk_target, active)
        limits = limit_report(base, arm, joint_limits, geometry)
        rejected = "replay control limits failed; returned baseline controls"
    else:
        rejected = None
    if rejected:
        for item in window_reports:
            if item.get("accepted"):
                item["accepted"] = False
                item["reason"] = rejected
    event_indices = sorted({i for phase in ("contact_mask", "active_carry_mask", "seat_hold_mask")
                            for i in transition_rows(masks[phase])})
    unchanged = bool(np.array_equal(controls[event_indices], source_control[event_indices]))
    protected_unchanged = bool(np.array_equal(
        controls[masks["protected_transition_mask"]], source_control[masks["protected_transition_mask"]]))
    derivatives_unchanged = event_q_derivatives_unchanged(
        controls, source_control, masks["event_rows"])
    if not unchanged or not protected_unchanged or not derivatives_unchanged:
        raise RuntimeError("contact-transition knots changed")
    commanded = np.asarray(trace["commanded_pad"], dtype=float)
    report = {
        "trace": str(args.trace),
        "geometry": str(args.geometry),
        "frames": len(frames),
        "source_frames_exact": bool(np.array_equal(frames, trace["source_frames"])),
        "active_carry_source_spans": masks["spans"]["active_carry"],
        "protected_transition_spans": masks["spans"],
        "phase_knots_source_frames": masks["knots"],
        "active_carry_mask": active.tolist(),
        "optimized_mask": free.tolist(),
        "protected_transition_mask": masks["protected_transition_mask"].tolist(),
        "contact_transition_controls_unchanged": unchanged,
        "protected_transition_controls_unchanged": protected_unchanged,
        "acquire_seat_q_velocity_acceleration_unchanged": derivatives_unchanged,
        "fk_target_definition": "SAPIEN FK from the saved baseline issued base and arm/torso controls",
        "baseline_fk_vs_commanded_pad": pose_summary(fk_target, commanded, active),
        "candidate_fk_deviation": fk_metrics,
        "baseline_limits": baseline_limits,
        "candidate_limits": attempted_limits,
        "soft_margin_excess_change_deg": (
            np.asarray(attempted_limits["soft_margin_excess_deg"])
            - np.asarray(baseline_limits["soft_margin_excess_deg"])).tolist(),
        "fk_tolerance": {"position_mm": POSE_POS_TOL_M * 1000.,
                         "orientation_deg": float(np.rad2deg(POSE_ROT_TOL_RAD))},
        "windows": window_reports,
        "optimized_rows": int(np.count_nonzero(np.any(np.abs(controls - source_control) > 1e-10, axis=1))),
        "baseline_normalized_smoothness_cost": smooth_cost(source_control, step_scale, *spans(active)[0]),
        "candidate_normalized_smoothness_cost": smooth_cost(controls, step_scale, *spans(active)[0]),
        "limits": limits,
        "rejected_reason": rejected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, source_frames=frames.copy(),
        base_se2_target=base.copy(), arm_joint_targets=arm.copy(),
        commanded_pad=commanded.copy(), executed_grip=np.asarray(trace["executed_grip"]).copy(),
        fk_world_pad_reference=fk_target.copy(), active_carry_mask=active.copy(),
        optimized_mask=free.copy(), protected_transition_mask=masks["protected_transition_mask"].copy(),
        seat_hold_rows=np.asarray(trace["seat_hold_rows"], dtype=bool).copy())
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

