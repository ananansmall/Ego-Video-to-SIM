#!/usr/bin/env python3
"""Summarize actual R1 wrist readback, base motion, and load transfer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from replay_multicontact import lrt, rg
from contact_replay_policy import locked_xy_drift_mm


def p95(v):
    return None if not len(v) else float(np.quantile(v, .95))


def pose_error(actual, target):
    # A single-hand replay legitimately has no verified poses for its other hand.
    if len(actual) == len(target) == 0:
        return np.empty(0), np.empty(0)
    return (np.linalg.norm(actual[:, :3, 3]-target[:, :3, 3], axis=1)*1000,
            np.rad2deg(Rotation.from_matrix(actual[:, :3, :3] @ target[:, :3, :3].transpose(0,2,1)).magnitude()))


def audit_carry(data, frames, cols):
    if "carry_permitted_rows" not in data or "command_pad_fk" not in data:
        return []
    permitted = data["carry_permitted_rows"]
    command = data["command_pad_fk"]
    position_step, angle_step = pose_error(command[1:], command[:-1])
    position_step = np.r_[np.nan, position_step]
    angle_step = np.r_[np.nan, angle_step]
    measured = np.linalg.solve(data["actual_object"], data["actual_pad"])
    live_anchor = data["live_carry_object_to_pad"] if "live_carry_object_to_pad" in data else None
    slip_mm = np.full(len(frames), np.nan)
    slip_deg = slip_mm.copy()
    reports = []
    # A short lock for clearance or a partial contact loss must not refresh the
    # measured grasp anchor. Only a completed withdrawal starts a new cycle.
    cycle_end = np.flatnonzero(data["withdrawal_clear"]) + 1
    for start, end in zip(np.r_[0, cycle_end], np.r_[cycle_end, len(frames)], strict=True):
        rows = start + np.flatnonzero(permitted[start:end])
        if not len(rows):
            continue
        prior = max(0, rows[0]-1)
        ref = np.broadcast_to(measured[prior], measured[rows].shape)
        slip_mm[rows], slip_deg[rows] = pose_error(measured[rows], ref)
        beyond = rows[slip_mm[rows] > 10.]
        base = data["base_world_se2"] if "base_world_se2" in data else data["base_se2"]
        obj = data["actual_object"][:, :2, 3]
        step_rows = rows[rows > 0]
        reports.append(dict(anchor_source_frame=int(frames[prior]),
                            first_source_frame=int(frames[rows[0]]),
                            last_source_frame=int(frames[rows[-1]]), permitted_rows=len(rows),
                            slip_max_mm=float(slip_mm[rows].max()), slip_max_deg=float(slip_deg[rows].max()),
                            first_slip_over_10mm=None if not len(beyond) else int(frames[beyond[0]]),
                            issued_step_p95_mm_deg=[p95(values[step_rows]) for values in (position_step, angle_step)],
                            issued_step_max_mm_deg=[None if not len(step_rows) else float(values[step_rows].max())
                                                    for values in (position_step, angle_step)],
                            base_net_xy_mm=float(np.linalg.norm(base[rows[-1], :2]-base[prior, :2])*1000.),
                            object_net_xy_mm=float(np.linalg.norm(obj[rows[-1]]-obj[prior])*1000.)))
        if live_anchor is not None:
            stored = live_anchor[rows]
            present = np.isfinite(stored).all(axis=(1, 2))
            reports[-1].update(live_anchor_rows=int(present.sum()),
                               anchor_matches_physical_pickup=bool(
                                   present.all() and np.allclose(stored, ref, rtol=0., atol=1e-8)))
    cols.update(carry_anchor_slip_mm=slip_mm, carry_anchor_slip_deg=slip_deg,
                right_issued_pad_step_mm=position_step, right_issued_pad_step_deg=angle_step)
    return reports


from replay_timing import replay_source_rows


def audit(package, out):
    pair_path = package/"paired_targets.npz"
    pair = np.load(pair_path, allow_pickle=False)
    data = np.load(out/"multicontact_trace.npz", allow_pickle=False)
    verdict = json.loads((out/"verdict.json").read_text())
    source_support_ids = data["support_ids"]
    support_ids = source_support_ids.copy()
    for row, support in verdict.get("effective_support_overrides", {}).items():
        support_ids[int(row)] = support
    frames = data["source_frames"]
    reference_rows = replay_source_rows(data, pair["src_frames"])
    terminal = np.arange(len(frames)) >= len(pair["src_frames"])
    if ("loaded_pair_sha256" in data and
            str(data["loaded_pair_sha256"].item()) != hashlib.sha256(pair_path.read_bytes()).hexdigest()):
        raise ValueError("Replay trace belongs to a different pair")
    t = data["sim_time_s"]
    dt = np.diff(t)
    base = data["base_se2"]
    delta = np.diff(base, axis=0)
    delta[:, 2] = np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2]))
    velocity = delta/dt[:, None]
    midpoint_dt = .5*(dt[1:]+dt[:-1])
    acceleration = np.diff(velocity, axis=0)/midpoint_dt[:, None]
    torso_q = data["q_actual"][:, data["arm_joint_indices"][6:9]]
    torso_pitch = np.rad2deg(lrt.torso_link_pitch(torso_q))
    torso_speed = np.diff(torso_pitch,axis=0)/dt[:,None]
    torso_accel = np.diff(torso_speed,axis=0)/midpoint_dt[:,None]
    steps = data["physics_substeps"]
    n = len(frames)
    cols = dict(source_frame=pair["src_frames"][reference_rows], replay_frame=frames,
                terminal_hold=terminal, sim_time_s=t, base_x_m=base[:,0], base_y_m=base[:,1],
                base_yaw_deg=np.rad2deg(base[:,2]),
                base_speed_m_s=np.r_[np.nan, np.linalg.norm(velocity[:,:2],axis=1)],
                base_yaw_speed_deg_s=np.r_[np.nan,np.rad2deg(velocity[:,2])],
                torso_link1_pitch_deg=torso_pitch[:,0], torso_link2_pitch_deg=torso_pitch[:,1],
                torso_link3_pitch_deg=torso_pitch[:,2],
                right_bilateral_steps=data["bilateral_substeps"],
                left_bilateral_steps=data["bilateral_substeps_left"],
                held_support_impulse_ns=data["held_support_impulse"],
                support_only_steps=data["support_only_substeps"], physics_steps=steps,
                release_authorized=data["authorized_release"], measured_opening=data["measured_opening"],
                support_id=support_ids, robot_support_collision_steps=data["support_collision_substeps"],
                left_release_authorized=data["authorized_release_left"],
                left_measured_opening=data["measured_opening_left"])
    base_gate = {}
    if "base_se2_target" in data:
        issued = data["base_se2_target"]
        issued_delta = np.diff(issued, axis=0, prepend=issued[:1])
        yaw_error = base[:, 2] - issued[:, 2]
        cols.update(
            base_target_x_m=issued[:, 0], base_target_y_m=issued[:, 1],
            base_target_yaw_deg=np.rad2deg(issued[:, 2]),
            base_issued_xy_step_mm=np.linalg.norm(issued_delta[:, :2], axis=1)*1000,
            base_issued_yaw_step_deg=np.abs(np.rad2deg(
                np.arctan2(np.sin(issued_delta[:, 2]), np.cos(issued_delta[:, 2])))),
            base_measured_xy_step_mm=np.r_[0., np.linalg.norm(delta[:, :2], axis=1)*1000],
            base_measured_yaw_step_deg=np.r_[0., np.abs(np.rad2deg(delta[:, 2]))],
            base_xy_error_to_issued_mm=np.linalg.norm(base[:, :2]-issued[:, :2], axis=1)*1000,
            base_yaw_error_to_issued_deg=np.abs(np.rad2deg(
                np.arctan2(np.sin(yaw_error), np.cos(yaw_error)))),
        )
        if "transport_lock_rows" in data:
            locked = data["transport_lock_rows"]
            for label, series in (("issued", issued), ("measured", base)):
                drift = locked_xy_drift_mm(series, locked)
                cols[f"locked_{label}_xy_drift_mm"] = drift
                if locked.any():
                    peak = int(np.nanargmax(drift))
                    base_gate[f"locked_{label}_xy_drift"] = dict(
                        max_mm=float(drift[peak]), source_frame=int(frames[peak]))
        for field, label in (("transport_lock_rows", "transport_locked"),
                             ("seat_hold_rows", "seat_hold"),
                             ("premature_transport_rows", "unreleased_plan_motion"),
                             ("unauthorized_issued_transport_rows", "unreleased_issued_motion"),
                             ("unauthorized_measured_transport_rows", "unreleased_measured_motion")):
            if field not in data:
                continue
            mask = data[field]
            cols[label] = mask
            rows = np.flatnonzero(mask)
            peaks = {}
            metrics = ("base_issued_xy_step_mm", "base_issued_yaw_step_deg",
                           "base_measured_xy_step_mm", "base_measured_yaw_step_deg",
                           "base_xy_error_to_issued_mm", "base_yaw_error_to_issued_deg")
            for metric in metrics if len(rows) else ():
                k = rows[np.argmax(cols[metric][rows])]
                peaks[metric] = dict(value=float(cols[metric][k]), source_frame=int(frames[k]))
            base_gate[label] = dict(frames=int(mask.sum()), peaks=peaks)
    if verdict.get("effective_support_overrides"):
        cols["source_support_id"] = source_support_ids
    for field in ("base_settled", "base_arrival_delayed_frames", "origin_support_ids",
                  "object_clearance_mm", "carry_permitted_rows", "transport_confirmed_rows",
                  "placement_active_rows", "release_drive_rows", "release_execute_authorized",
                  "release_jaw_request_m", "release_stable_steps", "carry_lift_correction_mm"):
        if field in data:
            cols[field] = data[field]
    for field in ("release_jaw_targets_m", "release_jaw_measured_m"):
        if field in data:
            for jaw in range(2):
                cols[f"{field[:-2]}_{jaw + 1}_m"] = data[field][:, jaw]
    all_wrists = {}
    for side in ("right", "left"):
        right = side == "right"
        actual_key = "actual_pad" if right else "actual_pad_left"
        if actual_key not in data:
            all_wrists[side] = dict(target_rows=0)
            continue
        reference = pair["T_world_pad" if right else "T_world_pad_left"][reference_rows]
        command = data["commanded_pad" if right else "target_pad_left"]
        valid = np.ones(n,bool) if right else data["left_pad_valid"]
        has_observation_mask = bool(right and "source_wrist_observed" in pair)
        observed = valid & ~terminal
        if has_observation_mask:
            observed &= pair["source_wrist_observed"][reference_rows]
        all_wrists[side] = dict(target_rows=int(valid.sum()),
                                source_observed_rows=int(observed.sum()) if has_observation_mask else None,
                                pair_error_rows=int(observed.sum()))
        for label, target, mask in (("pair",reference,observed), ("command",command,valid)):
            p, a = pose_error(data[actual_key][mask], target[mask])
            all_wrists[side][f"actual_vs_{label}_p95_mm_deg"] = [p95(p), p95(a)]
            for what, v in (("position_mm",p), ("angle_deg",a)):
                column = np.full(n,np.nan)
                column[mask] = v
                cols[f"{side}_{label}_{what}"] = column
        if right and "right_task_pad" in data:
            task = data["right_task_pad"]
            for name, first, second, mask in (("pair_to_task", reference, task, observed),
                                               ("task_to_command", task, command, valid)):
                position, angle = pose_error(first[mask], second[mask])
                all_wrists[side][name+"_p95_mm_deg"] = [p95(position), p95(angle)]
                for suffix, values in (("mm", position), ("deg", angle)):
                    column = np.full(n, np.nan)
                    column[mask] = values
                    cols[f"right_{name}_{suffix}"] = column
        plan_key = "held_plan_"+side
        if plan_key in data:
            planned = data[plan_key]
            bilateral_steps = cols[f"{side}_bilateral_steps"]
            verified = planned & (bilateral_steps >= np.ceil(.6*steps))
            x = np.linalg.inv(data["actual_object"][verified]) @ data[actual_key][verified]
            p, a = pose_error(x, data["measured_grasp_anchor_"+side][verified])
            all_wrists[side].update(locked_plan_rows=int(planned.sum()), locked_verified_rows=int(verified.sum()),
                                    probed_grasp_deviation_p95_mm_deg=[p95(p),p95(a)])
            # Compare repeated command-space pose and actual grasp separately.
            actual = np.full(n,np.nan)
            actual[verified] = p
            cols[f"{side}_true_grasp_slip_mm"] = actual

    carry = audit_carry(data, frames, cols)
    placements = []
    object_pose = data["actual_object"]
    support_names = data["support_names"].tolist()
    loads = data["support_impulse_by_name"]
    lookup = {name: k for k,name in enumerate(support_names)}
    active_load = np.array([loads[lookup[name], i] if name in lookup else 0.
                            for i,name in enumerate(support_ids)])
    cols["active_support_impulse_ns"] = active_load
    cols["ground_contact_steps"] = data["ground_contact_substeps"] if "ground_contact_substeps" in data else np.zeros(n,int)
    for event in data["release_event_indices"]:
        next_edges = data["release_event_indices"][data["release_event_indices"] > event]
        bound = int(next_edges[0]) if len(next_edges) else n
        clear = np.flatnonzero(data["withdrawal_clear"][event:bound])+event
        opened = np.flatnonzero(data["measured_opening"][event:bound])+event
        back = slice(max(0,int(event)-2),int(event)+1)
        this = dict(support=str(support_ids[event]), authorize=int(frames[event]),
                    measurable_preopening_source_frames=frames[back].tolist(),
                    simultaneous_held_load_ns=data["held_support_impulse"][back].tolist(),
                    bilateral_steps_at_authorization=int(data["bilateral_substeps"][event]),
                    measured_open=None if not len(opened) else int(frames[opened[0]]), independent=None)
        if len(clear):
            start = clear[0]
            end = start
            while end < bound and data["support_only_substeps"][end] == steps[end] and support_ids[end] == this["support"]:
                end += 1
            xy = object_pose[start:end,:2,3]
            if len(xy):
                reference = end-1 if source_support_ids[end-1] == this["support"] else event
                requested = pair["T_world_object"][reference_rows[reference]]
                vertical_axis = int(np.argmax(np.abs(requested[2,:3])))
                pitch = abs(object_pose[end-1,2,vertical_axis])
                final_rotation_error = Rotation.from_matrix(object_pose[end-1,:3,:3]@requested[:3,:3].T)
                this.update(independent=int(frames[start]), independent_until=int(frames[end-1]),
                            independent_steps=int(steps[start:end].sum()),
                            independent_seconds=float(steps[start:end].sum()/250),
                            maximum_xy_motion_mm=float(np.linalg.norm(xy-xy[0],axis=1).max()*1000),
                            object_local_vertical_axis="xyz"[vertical_axis],
                            final_tilt_deg=float(np.rad2deg(np.arccos(np.clip(pitch,0,1)))),
                            final_orientation_error_to_pair_deg=float(np.rad2deg(final_rotation_error.magnitude())),
                            final_xy_to_pair_mm=float(np.linalg.norm(xy[-1]-requested[:2,3])*1000))
        placements.append(this)

    stations = []
    if "base_reference_se2" in pair:
        reference = pair["base_reference_se2"][reference_rows].copy()
        reference[:,:2] -= np.asarray(rg.R1_BASE_P)[:2]
        window = int(max(1, np.round(.45*float(data["source_fps"]))))
        for side, windows in verdict.get("probe_contact_windows", {}).items():
            for contact in windows:
                for field in ("acquired", "release_intent"):
                    f = contact[field]
                    if f is None:
                        continue
                    k = int(np.searchsorted(frames,f))
                    r = np.arange(max(0,k-window),k+1)
                    error = np.linalg.norm(base[r,:2]-reference[k,:2],axis=1)
                    yaw = np.rad2deg(np.abs(np.angle(np.exp(1j*(base[r,2]-reference[k,2])))))
                    inside = (error <= .04) & (yaw <= 8)
                    got = np.flatnonzero(~inside)
                    first = (0 if not len(got) else int(got[-1])+1) if inside[-1] else None
                    stations.append(dict(side=side, event=field, frame=int(f),
                        measured_lead_s=None if first is None else float(t[k]-t[r[first]]),
                        frame_error_mm=float(error[-1]*1000), yaw_error_deg=float(yaw[-1])))

    with (out/"contact_replay_frames.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(zip(*cols.values(), strict=True))
    result = dict(frames=n, verdict=verdict, wrist=all_wrists, station_checks=stations,
                  placements=placements, carry=carry, base_gate=base_gate, torso=dict(
                    pitch_abs_max_deg=np.abs(torso_pitch).max(axis=0).tolist(),
                    pitch_speed_abs_p95_deg_s=[p95(abs(v)) for v in torso_speed.T],
                    pitch_acceleration_abs_p95_deg_s2=[p95(abs(v)) for v in torso_accel.T]),
                  base=dict(net_travel_m=float(np.linalg.norm(base[-1,:2]-base[0,:2])),
                    path_m=float(np.linalg.norm(delta[:,:2],axis=1).sum()),
                    xy_speed_p95_m_s=p95(np.linalg.norm(velocity[:,:2],axis=1)),
                    yaw_rate_p95_deg_s=p95(np.rad2deg(abs(velocity[:,2]))),
                    xy_accel_p95_m_s2=p95(np.linalg.norm(acceleration[:,:2],axis=1)),
                    yaw_accel_p95_deg_s2=p95(np.rad2deg(abs(acceleration[:,2])))))
    (out/"contact_replay_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.package, args.output)
