"""Screen a frozen world-frame release station and its continuous seated IK."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
import trimesh

from pipeline.agent3.stage2.large_range_track import torso_pitch_coordinates, torso_pitch_project
from pipeline.agent3.test.checks.plan_release_station import PAD_FORWARD, world_from_base
from pipeline.shared.robot_config import urdf_path
from pipeline.validate_mobile_suite import digest, verify_geometry


def screen(package, physics, config, support, measured_grasp=False, pickup_grasp=False, *, mesh_grasp=None, arrival_grasp=False):
    geometry = json.loads((package / "geometry.json").read_text())
    verify_geometry(package, None)
    pair_file = package / "paired_targets.npz"
    pair_sha = digest(pair_file)
    trace_file = physics / "multicontact_trace.npz"
    pair = np.load(pair_file, allow_pickle=False)
    trace = np.load(trace_file, allow_pickle=False)
    if str(pair["base_yaw_convention"]) != "world" or str(trace["loaded_pair_sha256"]) != pair_sha:
        raise ValueError("Expected frozen world route with a matching baseline trace")
    release_rows = [i for i in np.flatnonzero(np.diff(pair["grip"].max(axis=1)) > .002) + 1
                    if pair["support_ids"][i] == support]
    intent = next((i for i in release_rows if pair["grip_states"][i] != pair["grip_states"][i-1]), None)
    if intent is None:
        raise ValueError("No confirmed source opening on this support")
    object_id = str(pair["object_ids"][intent])
    released_rows = trace["release_event_indices"]
    screen_grasp = measured_grasp or pickup_grasp or arrival_grasp or mesh_grasp is not None
    if screen_grasp:
        aligned = np.flatnonzero((trace["source_frames"] == pair["src_frames"][intent])
                                 & (trace["support_ids"] == support)
                                 & trace["base_settled"] & trace["bilateral"])
        if aligned.size != 1:
            raise ValueError("Need one settled, bilateral measurement at the source release cue")
        grasp_row = int(aligned[0])
    else:
        grasp_row, = released_rows[trace["support_ids"][released_rows] == support]
    previous = max((int(row) for row in released_rows if row < grasp_row), default=-1)
    rows = np.arange(previous + 1, grasp_row + 1)
    lowering = rows[trace["carry_lower_started_rows"][rows]]
    if not lowering.size:
        raise ValueError("No continuous lowering was reached before authorization")
    lower = int(lowering[0])
    if not trace["live_carry_anchor_rows"][lower]:
        raise ValueError("No measured carry grasp before the lowering")
    anchor_row = grasp_row if measured_grasp else lower
    grasp_source = "measured_at_source_release_cue" if measured_grasp else "carry_anchor"
    live = trace["live_carry_object_to_pad"][lower]
    if pickup_grasp:
        raised = rows[(rows < lower) & trace["transport_confirmed_rows"][rows] & trace["bilateral"][rows]]
        if not raised.size:
            raise ValueError("No measured bilateral pickup above the lift gate before lowering")
        anchor_row = int(raised[0])
        grasp_source = "measured_at_first_transport_confirmation"
    if arrival_grasp:
        anchor_row = lower - 1
        if anchor_row <= previous or not (trace["base_settled"][lower] and trace["bilateral"][anchor_row]):
            raise ValueError("Lowering requires a measured bilateral grasp and settled base")
        grasp_source = "measured_at_station_arrival"
    if measured_grasp or pickup_grasp or arrival_grasp:
        live = np.linalg.solve(trace["actual_object"][anchor_row], trace["actual_pad"][anchor_row])
    if mesh_grasp is not None:
        source_frame, pose = mesh_grasp
        live = np.asarray(pose, dtype=float)
        if (live.shape != (4, 4) or not np.isfinite(live).all()
                or not np.allclose(live[3], [0, 0, 0, 1])
                or not np.allclose(live[:3, :3].T @ live[:3, :3], np.eye(3), atol=1e-6)
                or np.linalg.det(live[:3, :3]) <= 0):
            raise ValueError("Mesh grasp requires a finite object-to-pad rigid pose")
        source_rows = np.flatnonzero((trace["source_frames"] == source_frame) & trace["bilateral"])
        if source_rows.size != 1 or source_rows[0] >= lower:
            raise ValueError("Mesh-grasp source frame must precede lowering and have measured bilateral contact")
        anchor_row = int(source_rows[0])
        grasp_source = "mesh_candidate_at_verified_source_grasp"
    seed_rows = list(dict.fromkeys((0, lower, grasp_row, anchor_row)))
    model_path = Path(urdf_path("r1"))
    model = pin.buildModelFromUrdf(str(model_path))
    data = model.createData()
    names = list(model.names)[1:]
    order = list(trace["initial_robot_joint_names"])
    columns = [order.index(name) for name in names]
    seeds = trace["q_actual"][seed_rows][:, columns]
    active = np.flatnonzero([name.startswith("right_arm_joint") for name in names])
    torso = np.flatnonzero([name.startswith("torso_joint") for name in names])
    axes = np.r_[active, torso]
    neutral = seeds[0].copy()
    neutral[axes] = pin.neutral(model)[axes]
    seeds = np.vstack((seeds, neutral))
    lo, hi = model.lowerPositionLimit[axes].copy(), model.upperPositionLimit[axes].copy()
    p_lo, p_hi = lo[6:9].copy(), hi[6:9].copy()
    lo[6:9], hi[6:9] = 0., 1.
    gates = json.loads(config.read_text())
    pitch = np.radians(geometry.get("torso_pitch_limit_deg", gates.get("torso", {}).get("pitch_limit_deg", [12., 16., 18.])))
    span = .001 * gates.get("verification", {}).get("rest_position_span_mm", 5.)
    hover = .001 * gates["physics_gates"]["lift_clearance_mm"]
    object_geometry = geometry["objects"][object_id]
    mesh = trimesh.load_mesh(package / object_geometry.get("collision_mesh", object_geometry["mesh"]), process=False)
    height = float(np.ptp(mesh.vertices[:, 2]))
    if height <= 0:
        raise ValueError("Seat stability requires a collision mesh with nonzero height")
    angle_budget = np.arctan2(span, height)
    goal = pair["T_world_object"][intent]
    levels = np.linspace(hover, 0., 6)
    targets = np.array([goal.copy() for _ in levels])
    targets[:, 2, 3] += levels
    targets = targets @ live
    frame = model.getFrameId("right_gripper_link")

    def pad(q, base):
        pin.framesForwardKinematics(model, data, q)
        world = base @ data.oMf[frame].homogeneous
        world[:3, 3] += PAD_FORWARD * world[:3, 0]
        return world

    for row, q in zip(seed_rows, seeds, strict=False):
        achieved = pad(q, world_from_base(trace["base_world_se2"][row]))
        np.testing.assert_allclose(achieved, trace["actual_pad"][row], atol=1e-5, rtol=0)

    stations = [("frozen_route", pair["base_reference_se2"][intent]),
                ("prior_issued", trace["base_world_se2_target"][grasp_row])]
    candidates = []
    for (label, se2), seed in product(stations, seeds):
        base = world_from_base(se2)
        q = seed.copy()
        corridor = []
        for target in targets:
            warm = q[axes].copy()
            projected = torso_pitch_project(warm[6:9], pitch)
            warm[6:9] = torso_pitch_coordinates(projected, p_lo, p_hi, pitch, encode=True)
            def residual(v):
                q[axes] = v
                q[torso[:3]] = torso_pitch_coordinates(v[6:9], p_lo, p_hi, pitch)
                achieved = pad(q, base)
                return np.r_[42. * (achieved[:3, 3] - target[:3, 3]),
                             2. * Rotation.from_matrix(target[:3, :3].T @ achieved[:3, :3]).as_rotvec(),
                             .005 * (v - warm)]
            fit = least_squares(residual, np.clip(warm, lo + 1e-8, hi - 1e-8),
                                bounds=(lo, hi), max_nfev=150)
            error = residual(fit.x)
            if label == "frozen_route":
                # With a reachable wrist, maximize acceptance headroom without
                # changing either its pose tolerance or the torso envelope.
                solved_q = q[axes].copy()
                pitch_matrix = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., -1.]])
                def wrist_constraint(v):
                    q[axes] = v[:-1]
                    m = pad(q, base)
                    return np.r_[42. * (m[:3, 3]-target[:3, 3]),
                                 2. * Rotation.from_matrix(target[:3, :3].T @ m[:3, :3]).as_rotvec()]
                physical_lo, physical_hi = model.lowerPositionLimit[axes], model.upperPositionLimit[axes]
                def clearance(v):
                    p = pitch_matrix @ v[6:9]
                    torso_margin = np.r_[pitch - v[-1] - p, pitch - v[-1] + p]
                    if not screen_grasp:
                        return torso_margin
                    return np.r_[torso_margin, v[:-1] - physical_lo - v[-1], physical_hi - v[:-1] - v[-1]]
                limits = list(zip(physical_lo, physical_hi))
                optimal = minimize(lambda v: -v[-1], np.r_[solved_q, 0.], method="SLSQP",
                                   bounds=limits + [(0., float(pitch.min()))],
                                   constraints=[{"type": "ineq", "fun": clearance}, {"type": "eq", "fun": wrist_constraint}],
                                   options={"maxiter": 80, "ftol": 1e-10})
                q[axes] = optimal.x[:-1] if optimal.success and np.min(clearance(optimal.x)) >= -1e-8 else solved_q
                achieved = pad(q, base)
                error = np.r_[42. * (achieved[:3, 3] - target[:3, 3]),
                              2. * Rotation.from_matrix(target[:3, :3].T @ achieved[:3, :3]).as_rotvec()]
            margin = np.min(np.r_[q[axes] - model.lowerPositionLimit[axes], model.upperPositionLimit[axes] - q[axes]])
            torso_pitch = np.cumsum(q[torso[:3]] * [1., 1., -1.])
            corridor.append(dict(arm_torso_rad=q[axes].tolist(), q_rad=q.tolist(),
                error_mm=float(np.linalg.norm(error[:3]) * 1000. / 42.),
                error_deg=float(np.degrees(np.linalg.norm(error[3:6]) / 2.)),
                joint_margin_deg=float(np.degrees(margin)), torso_pitch_deg=np.degrees(torso_pitch).tolist()))
        max_step = float(np.degrees(np.max(np.abs(np.diff([r["arm_torso_rad"] for r in corridor],axis=0)))))
        position = max(r["error_mm"] for r in corridor)
        orientation = max(r["error_deg"] for r in corridor)
        step_max = gates.get("ik", {}).get("joint_step_max_deg", 10.)
        valid = (position <= span * 1000 and orientation <= np.degrees(angle_budget)
                 and max_step <= step_max and min(r["joint_margin_deg"] for r in corridor) >= 0.)
        candidates.append(dict(station=label, world_se2=se2.tolist(), waypoints=corridor, max_step_deg=max_step,
            max_error_mm=position, max_error_deg=orientation, ik_eligible=bool(valid),
            torso_headroom_deg=float(np.min(np.degrees(pitch) - np.abs(
                [r["torso_pitch_deg"] for r in corridor])))))
    allowed = [c for c in candidates if c["station"] == "frozen_route" and c["ik_eligible"]]
    def rank(candidate):
        headroom = candidate["torso_headroom_deg"]
        if screen_grasp:
            headroom = min(headroom, *(point["joint_margin_deg"] for point in candidate["waypoints"]))
        return -headroom, candidate["max_error_mm"], candidate["max_error_deg"]

    selected = min(allowed, key=rank) if allowed else None
    return dict(grasp_source=grasp_source, source_grasp_frame=int(trace["source_frames"][anchor_row]), pair_sha256=pair_sha, trace_sha256=digest(trace_file), config_sha256=digest(config),
        geometry_sha256=digest(package/"geometry.json"), urdf_sha256=digest(model_path), object_id=object_id,
        support_id=support, opening_source_frame=int(pair["src_frames"][intent]), joint_names=names,
        position_budget_mm=1000*span, orientation_budget_deg=float(np.degrees(angle_budget)),
        torso_limits_deg=np.degrees(pitch).tolist(), world_T_object_seat=goal.tolist(),
        object_to_pad=live.tolist(), lower_world_pad=targets.tolist(), selected=selected, candidates=candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "physics", "config"):
        parser.add_argument(name, type=Path)
    parser.add_argument("support")
    grasp = parser.add_mutually_exclusive_group()
    grasp.add_argument("--measured-grasp", action="store_true")
    grasp.add_argument("--pickup-grasp", action="store_true")
    grasp.add_argument("--arrival-grasp", action="store_true")
    args = parser.parse_args()
    print(json.dumps(screen(args.package, args.physics, args.config, args.support,
                            args.measured_grasp, args.pickup_grasp, arrival_grasp=args.arrival_grasp), indent=2, allow_nan=False))
