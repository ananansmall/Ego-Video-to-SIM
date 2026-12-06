"""Joint XY/yaw screen from a verified baseline using both wrists and mounted head FK."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from pipeline.shared.robot_config import ROBOTS, urdf_path
from pipeline.validate_mobile_suite import digest, verify_geometry

PAD_FORWARD = ROBOTS["r1"]["pad_fwd"]
OPTICAL_TO_SAPIEN = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])


def world_from_base(base):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("z", base[2]).as_matrix()
    transform[:2, 3] = base[:2]
    return transform


def camera_margin(head, vertices, intrinsic, size):
    rays = (vertices - head[:3, 3]) @ head[:3, :3]
    if (rays[:, 2] <= 0).any():
        return None
    pixels = (rays @ intrinsic.T)[:, :2] / rays[:, 2, None]
    return float(np.min(np.minimum(pixels, size - 1 - pixels)))


def plan(package, physics, config, *, screen_occlusion=False, fixed_station=None,
         baseline_station=False, support_id=None, joint_names=None):
    fixed = fixed_station is not None or baseline_station
    geometry_path = package / "geometry.json"
    geometry = json.loads(geometry_path.read_text())
    verify_geometry(package, None)
    pair_sha = digest(package / "paired_targets.npz")
    trace_path = physics / "multicontact_trace.npz"
    verdict = json.loads((physics / "verdict.json").read_text())
    if verdict["loaded_pair_sha256"] != pair_sha:
        raise ValueError("Baseline verdict differs from the frozen pair")
    model_path = Path(urdf_path("r1"))
    model = pin.buildModelFromUrdf(str(model_path))
    data = model.createData()
    names = list(model.names)[1:]
    hands = ("right", "left")
    tips = [model.getFrameId(side + "_gripper_link") for side in hands]
    head = model.getFrameId("zed_link")
    active = np.flatnonzero(["_arm_joint" in name for name in names])
    torso = np.flatnonzero([name.startswith("torso_joint") for name in names])
    with np.load(trace_path, allow_pickle=False) as t, np.load(physics / "camera_poses.npz") as cam:
        if t["loaded_pair_sha256"].item() != pair_sha or not np.array_equal(t["source_frames"], cam["source_frames"]):
            raise ValueError("Baseline trace or camera timeline differs from the frozen replay")
        events = t["release_event_indices"]
        releases = [int(i) for i in events if support_id is None or t["support_ids"][i] == support_id]
        if len(releases) != 1:
            raise ValueError("Select exactly one recorded release with --support-id")
        auth, = releases
        if not any(record["release_source_frame"] == int(t["source_frames"][auth])
                   and record["rested"] and record["settle_source_seconds"] >= 1.
                   for record in verdict["released_rest_records"]):
            raise ValueError("Selected baseline release must have one second of independent support")
        start = max((int(i) for i in events if i < auth), default=-1) + 1
        end = min((int(i) for i in events if i > auth), default=len(t["source_frames"]))
        opens = np.flatnonzero(t["measured_opening"][auth:end])
        support_match = t["support_ids"][start:auth + 1] == t["support_ids"][auth]
        lower = np.flatnonzero(t["carry_lower_started_rows"][start:auth + 1] & support_match) + start
        if not opens.size or not lower.size:
            raise ValueError("Expected measured opening after continuous lowering")
        rows = np.unique([lower[0], auth, auth + opens[0]])
        if fixed:
            clear = np.flatnonzero(t["withdrawal_clear"][auth:end])
            if not clear.size:
                raise ValueError("Fixed station screen requires measured retreat clearance")
            rows = np.unique(np.r_[rows, np.linspace(auth + opens[0], auth + clear[0], 6).astype(int)])
        has_left_wrist = "left_pad_valid" in t and bool(t["left_pad_valid"].any())
        bilateral = has_left_wrist and bool(t["left_pad_valid"][rows].all())
        if has_left_wrist and not bilateral and not baseline_station:
            raise ValueError("Observed left wrist must be valid at each station sample")
        order = list(t["initial_robot_joint_names"]) if joint_names is None else joint_names
        columns = [order.index(name) for name in names]
        baseline = t["q_actual"][rows][:, columns]
        bases = t["base_world_se2_target"][rows]
        measured_bases = t["base_world_se2"][rows]
        rot = t["actual_object"][rows]
        measured = (np.stack((t["actual_pad"][rows], t["actual_pad_left"][rows]), axis=1)
                    if bilateral else t["actual_pad"][rows, None])
        desired = measured if baseline_station or not bilateral else np.stack(
            (t["right_task_pad"][rows], t["target_pad_left"][rows]), axis=1)
        cameras, intrinsic, size = cam["T_world_head_sapien"][rows], cam["K_head"], cam["head_size_wh"]
        support = str(t["support_ids"][auth])
    mesh_path = package / geometry["objects"][verdict["object_id"]].get(
        "collision_mesh", geometry["objects"][verdict["object_id"]]["mesh"])
    object_mesh = trimesh.load_mesh(mesh_path, process=False)
    mesh = np.asarray(object_mesh.vertices)
    occlusion = None
    if screen_occlusion:
        from pipeline.agent3.test.checks.release_station_occlusion import RightArmVisibility
        occlusion = RightArmVisibility(model_path, model, object_mesh, intrinsic, size)
    hulls = [mesh @ pose[:3, :3].T + pose[:3, 3] for pose in rot]

    def poses(q, base):
        pin.framesForwardKinematics(model, data, q)
        transform = world_from_base(base)
        wrists = [transform @ data.oMf[tip].homogeneous for tip in tips]
        for wrist in wrists:
            wrist[:3, 3] += PAD_FORWARD * wrist[:3, 0]
        # zed_link has optical axes for K; recorded SAPIEN poses are converted below.
        return wrists, transform @ data.oMf[head].homogeneous

    for q, base, expected_cam, expected_hands in zip(baseline, measured_bases, cameras, measured):
        wrists, zed = poses(q, base)
        zed[:3, :3] = zed[:3, :3] @ OPTICAL_TO_SAPIEN
        np.testing.assert_allclose(zed, expected_cam, atol=1e-5, rtol=0)
        np.testing.assert_allclose(wrists[:len(expected_hands)], expected_hands, atol=1e-5, rtol=0)

    ik = json.loads(config.read_text()).get("ik", {})
    reserve_deg = .5 * float(ik.get("joint_step_max_deg", 10.)) if screen_occlusion else 0.
    joint_reserve = np.deg2rad(reserve_deg) if not bilateral and not baseline_station else 0.
    radius = float(geometry.get("base_reference_xy_tolerance_m", .35))
    yaw = np.deg2rad(float(geometry.get("base_reference_yaw_tolerance_deg",
                                         ik.get("base_reference_yaw_tolerance_deg", 30.))))
    offsets = np.array(list(product((0., -.25, .25, -.5, .5), repeat=3))) * [radius, radius, yaw]
    pitch_envelope = np.deg2rad(verdict["hard_gates"]["torso_pitch_limit_deg"])
    candidates = []
    fixed_refs = None
    if fixed:
        station = bases[-1].copy()
        if fixed_station is not None:
            old = json.loads(fixed_station.read_text())
            if old["pair_sha256"] != pair_sha or old["support_id"] != support:
                raise ValueError("Fixed station comes from another pair or support")
            station = np.add(old["nominal_station_world_m_rad"], old["selected"]["offset_world_m_rad"])
        step = .5 * float(ik.get("joint_step_max_deg", 10.))
        torso_offsets = np.deg2rad(step) * np.array(list(product((-1., 0., 1.), repeat=4)))
        center = baseline[np.searchsorted(rows, auth + opens[0]), torso].copy()
        if baseline_station:
            signs = np.array([1., 1., -1.])
            pitch = np.clip(np.cumsum(center[:3] * signs), -pitch_envelope, pitch_envelope)
            center[:3] = np.diff(np.r_[0., pitch]) * signs
        fixed_refs = center + torso_offsets
        desired = measured
        bases = np.repeat(station[None], len(rows), axis=0)
        offsets = np.zeros((len(fixed_refs), 3))

    def fit(q_nominal, station, goals, axes, hull=None):
        q = q_nominal.copy()
        lo, hi = model.lowerPositionLimit[axes] + joint_reserve, model.upperPositionLimit[axes] - joint_reserve

        def residual(state):
            q[axes] = state
            wrists, zed = poses(q, station)
            errors = [np.r_[42. * (actual[:3, 3] - goal[:3, 3]),
                            2. * Rotation.from_matrix(goal[:3, :3].T @ actual[:3, :3]).as_rotvec()]
                      for actual, goal in zip(wrists, goals)]
            if hull is not None:
                xyz = (hull - zed[:3, 3]) @ zed[:3, :3]
                uv = (xyz @ intrinsic.T)[:, :2] / np.maximum(xyz[:, 2, None], 1e-4)
                edge = np.maximum(np.r_[1. - uv.min(0), uv.max(0) - size + 2.], 0.)
                pitch = np.cumsum(q[torso[:3]] * [1, 1, -1])
                errors.extend([3. * edge / np.tile(intrinsic.diagonal()[:2], 2),
                               2. * np.maximum(np.abs(pitch) - pitch_envelope, 0.)])
            errors.append(.05 * (state - q_nominal[axes]))
            return np.concatenate(errors)

        fitted = least_squares(residual, np.clip(q[axes], lo, hi), bounds=(lo, hi), max_nfev=55)
        q[axes] = fitted.x
        return q

    if not bilateral:
        active = np.array([i for i in active if names[i].startswith("right_arm")])
    for index, offset in enumerate(offsets):
        stations = bases + offset
        record = {"offset_world_m_rad": offset.tolist(), "samples": []}
        candidates.append(record)
        # Choose one shared torso posture in advance, then use it at every station sample.
        axes = np.r_[active, torso]
        anchor = baseline[-1].copy()
        if fixed_refs is None:
            if not bilateral:
                anchor[torso[-1]] = 0.
            anchor = fit(anchor, stations[-1], desired[-1], axes, hulls[-1])
        else:
            anchor[torso] = fixed_refs[index]
            pitch = np.cumsum(anchor[torso[:3]] * [1, 1, -1])
            if (np.any(np.abs(pitch) > pitch_envelope)
                    or np.any(anchor[torso] < model.lowerPositionLimit[torso])
                    or np.any(anchor[torso] > model.upperPositionLimit[torso])):
                record["status"] = "screen_failed"
                continue
        planned_pitch = np.cumsum(anchor[torso[:3]] * [1, 1, -1])
        record["torso_reference_rad"] = anchor[torso].tolist()
        record["torso_link_pitch_deg"] = np.degrees(planned_pitch).tolist()
        visibility = []
        for q_nominal, station, goals, hull, object_pose in zip(baseline, stations, desired, hulls, rot):
            seed = q_nominal.copy()
            seed[torso] = anchor[torso]
            q = fit(seed, station, goals, active)
            wrists, zed = poses(q, station)
            visibility.append(camera_margin(zed, hull, intrinsic, size))
            pos = [1e3 * float(np.linalg.norm(actual[:3, 3] - goal[:3, 3]))
                   for actual, goal in zip(wrists, goals)]
            angle = [float(np.degrees(Rotation.from_matrix(goal[:3, :3].T @ actual[:3, :3]).magnitude()))
                     for actual, goal in zip(wrists, goals)]
            margin = float(np.degrees(np.min(np.r_[
                q[axes] - model.lowerPositionLimit[axes], model.upperPositionLimit[axes] - q[axes]])))
            sample = {"right_left_error_mm": pos, "right_left_error_deg": angle,
                      "joint_margin_deg": margin,
                      "max_arm_change_deg": float(np.degrees(np.max(np.abs(q[active]-q_nominal[active]))))}
            if occlusion is not None:
                sample["visibility"] = occlusion.score(zed, object_pose, world_from_base(station), data)
            record["samples"].append(sample)
        record["hull_edge_margin_px"] = visibility
        record["status"] = ("eligible" if np.all(np.abs(planned_pitch) <= pitch_envelope)
                            and all(value is not None and value >= 0. for value in visibility) and all(
            max(s["right_left_error_mm"]) <= 30. and max(s["right_left_error_deg"]) <= 12.
            and s["joint_margin_deg"] > 0. for s in record["samples"]) else "screen_failed")
    def rank(candidate):
        samples = candidate["samples"]
        visibility = ()
        if occlusion is not None:
            blocked = [sample["visibility"]["occluded_fraction"] for sample in samples]
            blocked = [1. if fraction is None else fraction for fraction in blocked]
            # Keep the weakest release sample visible before optimizing average exposure.
            visibility = (max(blocked), float(np.mean(blocked)))
        return (*visibility, -min(s["joint_margin_deg"] for s in samples),
                max(s["max_arm_change_deg"] for s in samples),
                np.linalg.norm(candidate["offset_world_m_rad"]))

    feasible = [c for c in candidates if c["status"] == "eligible"]
    # The release plan needs headroom as well as a good view. Use the same
    # half-row joint step used by the shared carry retiming policy.
    selectable = [c for c in feasible if min(s["joint_margin_deg"] for s in c["samples"]) >= reserve_deg]
    chosen = min(selectable, key=rank) if selectable else None
    carry = {"carry_torso_reference_rad": old["selected"]["torso_reference_rad"]} if fixed_station is not None else {}
    return {**carry, "fixed_station_posture": fixed, "posture_only": baseline_station, "bilateral": bilateral, "occlusion_screened": screen_occlusion, "station_min_screened_joint_margin_deg": reserve_deg,
            "selectable_count": len(selectable), "pair_sha256": pair_sha, "geometry_sha256": digest(geometry_path),
            "physics_config_sha256": digest(config), "baseline_trace_sha256": digest(trace_path),
            "urdf_sha256": digest(model_path), "support_id": support, "execution_rows": rows.tolist(),
            "nominal_station_world_m_rad": bases[-1].tolist(), "selected": chosen,
            "candidate_count": len(candidates), "eligible_count": len(feasible), "candidates": candidates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "physics", "config"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--screen-occlusion", action="store_true")
    parser.add_argument("--fixed-station", type=Path, help="Search shared torso and bilateral branches along release at the frozen station")
    parser.add_argument("--baseline-station", action="store_true", help="Screen a posture without editing the baseline base route")
    parser.add_argument("--support-id")
    parser.add_argument("--joint-names", type=Path, help="Active joint order of a historical trace")
    args = parser.parse_args()
    if args.baseline_station and args.fixed_station is not None:
        parser.error("choose one fixed-station source")
    print(json.dumps(plan(args.package, args.physics, args.config, screen_occlusion=args.screen_occlusion or args.fixed_station is not None or args.baseline_station,
                          fixed_station=args.fixed_station, baseline_station=args.baseline_station,
                          support_id=args.support_id,
                          joint_names=json.loads(args.joint_names.read_text()) if args.joint_names else None),
                     indent=2, allow_nan=False))
