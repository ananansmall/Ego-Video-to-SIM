import argparse
import csv
import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ap = argparse.ArgumentParser(description="Bounded two-hand static IK probe for HOT3D 002078")
ap.add_argument("repo", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--candidate-dir", type=Path, help="Directory containing candidate_poses.npz and axis_frames.csv")
ap.add_argument("--frames", type=int, nargs="+", default=[12, 110])
ap.add_argument("--static-seeds", type=int, nargs="+", default=[0, 1, 2, 3])
a = ap.parse_args()
repo = a.repo.resolve()
out = a.out.resolve()
out.mkdir(parents=True, exist_ok=True)
root = repo / "outputs/experiments/mobile-iteration-20261203/stage0-axes/hot3d"
candidate_dir = a.candidate_dir.resolve() if a.candidate_dir else None
poses_path = candidate_dir / "candidate_poses.npz" if candidate_dir else root / "axis_poses.npz"
frames_path = candidate_dir / "axis_frames.csv" if candidate_dir else root / "axis_frames.csv"
selection_path = candidate_dir / "selection.json" if candidate_dir else None
trace_path = repo / "outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/parent-svd/dual_stage0_trace.npz"
package = repo / "inputs/frozen/hot3d/package"
geometry_path = package / "geometry.json"
source_video = repo / "inputs/frozen/hot3d/hot3d_002078_214camera.mp4"
poses = np.load(poses_path, allow_pickle=False)
with frames_path.open(newline="") as f:
    prior_rows = {int(row["source_frame"]): row for row in csv.DictReader(f)}
geometry = json.loads(geometry_path.read_text())
selection = json.loads(selection_path.read_text()) if selection_path and selection_path.is_file() else {}
gates = selection.get("gates", {})
position_gates = gates.get("position_p95_max_mm", [30.0, 60.0])
orientation_gates = gates.get("orientation_p95_max_deg", [12.0, 25.0])
render = runpy.run_path(str(repo / "pipeline/agent3/stage0/stage0_render.py"))
scene, robot = render["_build_scene"]()
_, supports = render["build_world"](
    scene, SimpleNamespace(geometry=geometry_path, support_names=None, scene_asset_dir=None), None, None)
from contact_replay_policy import body_support_clearance
clearance = body_support_clearance(robot, supports, float(geometry.get("support_height_m", .045)))

arm, torso, _fingers, left = render["build_joint_indices"](robot)
selected = list(arm + torso + left)
joints = robot.get_active_joints()
names = [joint.get_name() for joint in joints]
assert names == [str(name) for name in poses["joint_names"].tolist()]
assert selected == arm + torso + left
actual_limits = np.vstack([joints[index].get_limits()[0] for index in selected])
solver_limits = np.vstack((actual_limits[:len(arm) + len(torso)], render["bp"]._limits("left")))
assert len(selected) == len(solver_limits)
neutral = np.r_[np.asarray(render["rg"].R1_RIGHT_PARK, float), np.zeros(len(torso)),
                np.asarray(render["rg"].R1_LEFT_START, float)]
seed_right = np.asarray(geometry["ik_initial_arm_seed_rad"], float)[:len(arm) + len(torso)]
free_seed = np.r_[seed_right, np.asarray(render["rg"].R1_LEFT_START, float)]
assert neutral.shape == free_seed.shape == (len(selected),)

load_trace = render["load_trace"](trace_path)
assert np.array_equal(load_trace["src_frames"], poses["frames"])
assert np.array_equal(load_trace["T_world_pad"], poses["right_target"])
assert np.array_equal(load_trace["T_world_pad_left"], poses["left_target"], equal_nan=True)
assert load_trace["hand_observed"][12] and load_trace["hand_observed_left"][12]
assert load_trace["hand_observed"][110] and load_trace["hand_observed_left"][110]

hashes = {}
for name, path in {
    "trace": trace_path,
    "pair": package / "paired_targets.npz",
    "geometry": geometry_path,
    "source_video": source_video,
    "pose_input": poses_path,
}.items():
    hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
if selection_path and selection_path.is_file():
    hashes["candidate_selection"] = hashlib.sha256(selection_path.read_bytes()).hexdigest()
manifest = json.loads((root / "svd_preview_manifest.json").read_text())
assert hashes["trace"] == manifest["stage0_sha256"]
assert hashes["pair"] == manifest["pair_sha256"]


def matrix_angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1.) / 2., -1., 1.))))


def wrapped_delta(a, b):
    return float(np.arctan2(np.sin(a - b), np.cos(a - b)))


def set_pose(base, qfull, qsel):
    robot.set_root_pose(render["base_pose"](*map(float, base)))
    q = qfull.copy()
    q[selected] = qsel
    robot.set_qpos(q)
    return q


def readback(frame, base, qfull, qsel):
    set_pose(base, qfull, qsel)
    right_p, right_R = render["bp"]._gripper_pad_fk(robot, "right", selected, qsel)
    left_p, left_R = render["bp"]._gripper_pad_fk(robot, "left", selected, qsel)
    robot.set_root_pose(render["base_pose"](*map(float, base)))
    q = qfull.copy()
    q[selected] = qsel
    robot.set_qpos(q)
    right_target = load_trace["T_world_pad"][frame, :3]
    left_target = load_trace["T_world_pad_left"][frame, :3]
    results = {}
    for side, p, R, target in (("right", right_p, right_R, right_target),
                                ("left", left_p, left_R, left_target)):
        results[side] = {
            "position_error_mm": float(np.linalg.norm(p - target[:, 3]) * 1000.),
            "orientation_error_deg": matrix_angle(target[:, :3], R),
        }
    margins = np.minimum(qsel - actual_limits[:, 0], actual_limits[:, 1] - qsel)
    solver_margins = np.minimum(qsel - solver_limits[:, 0], solver_limits[:, 1] - qsel)
    names_group = {"right": list(range(len(arm))),
                   "torso": list(range(len(arm), len(arm) + len(torso))),
                   "left": list(range(len(arm) + len(torso), len(selected)))}
    for side, indices in names_group.items():
        nearest = indices[int(np.argmin(margins[indices]))]
        results[side + "_min_URDF_margin_deg"] = float(np.degrees(margins[indices].min()))
        results[side + "_nearest_URDF_limit_joint"] = names[selected[nearest]]
    nearest_solver = int(np.argmin(solver_margins))
    results["all_min_solver_margin_deg"] = float(np.degrees(solver_margins.min()))
    results["nearest_solver_limit_joint"] = names[selected[nearest_solver]]
    results["body_support_proxy_clearance_mm"] = float(clearance().min() * 1000.)
    results["q_selected_rad"] = qsel.tolist()
    return results


def solve_static(frame, mode, previous_q=None, seed=0, seed_q=None):
    base = poses["base"][frame].copy()
    primary = load_trace["T_world_pad"][frame, :3]
    secondary = load_trace["T_world_pad_left"][frame, :3]
    if mode == "step_limited_fixed_base":
        if previous_q is None:
            raise ValueError("step-limited mode requires the preceding recorded joint state")
        ref = base.copy()
        initial_state = np.r_[0., 0., 0., previous_q]
        initial_seed = None
        base_range, yaw_max = 1e-8, 1e-8
    elif mode == "same_station_static":
        ref = base.copy()
        initial_state = None
        q_seed = free_seed if seed_q is None else np.asarray(seed_q, float)
        initial_seed = np.r_[0., 0., 0., q_seed]
        base_range, yaw_max = 1e-8, 1e-8
    else:
        ref = base.copy()
        initial_state = None
        initial_seed = np.r_[0., 0., 0., free_seed]
        base_range, yaw_max = .35, .5
    result = render["lrt"].solve_wbc_track(
        robot, "right", selected, solver_limits, np.asarray([ref[0]]), np.asarray([ref[1]]),
        [(primary[:, 3], primary[:, :3])], np.asarray([primary[:, 3]]), render["base_pose"],
        render["bp"]._gripper_pad_fk,
        ref_yaw=np.asarray([ref[2]]), initial_state=initial_state, initial_seed=initial_seed,
        base_range=base_range, yaw_max=yaw_max, n_local=0, n_rand=4, max_nfev=70, escape_n=0,
        optimize_continuity=True, w_pos=42., w_ori=2., w_base=.4, w_yaw=.15,
        w_cont=.35, w_bcont=1., q_neutral=neutral, acceleration_weight=.3,
        base_step_max=.025, yaw_step_max=3., joint_step_max=10., seed=seed,
        torso_pitch=np.radians([12., 16., 18.]), torso_soft_env=True,
        torso_soft_tilt_weight=2., torso_swing_weight=1., torso_yaw_weight=1.,
        body_clearance=clearance,
        secondary_tgt=[(secondary[:, 3], secondary[:, :3])])
    candidate_base = result[0][0]
    candidate_q = result[1][0]
    qfull = poses["q"][frame].copy()
    read = readback(frame, candidate_base, qfull, candidate_q)
    read.pop("q_selected_rad")
    previous = poses["q"][frame - 1, selected] if previous_q is None else previous_q
    delta = np.degrees(np.abs(candidate_q - previous))
    right_slice = slice(0, len(arm))
    torso_slice = slice(len(arm), len(arm) + len(torso))
    left_slice = slice(len(arm) + len(torso), len(selected))
    prev_base = poses["base"][frame - 1]
    base_translation_mm = float(np.linalg.norm(candidate_base[:2] - prev_base[:2]) * 1000.)
    base_yaw_deg = abs(np.degrees(wrapped_delta(candidate_base[2], prev_base[2])))
    read.update({
        "mode": mode,
        "frame": int(frame),
        "random_seed": int(seed),
        "solver_reported_worst_position_error_mm": float(result[2][0]),
        "solver_reported_worst_orientation_error_deg": float(result[3][0]),
        "base_xyz_yaw": candidate_base.tolist(),
        "base_offset_from_warm_branch_xy_mm": float(np.linalg.norm(candidate_base[:2] - base[:2]) * 1000.),
        "base_offset_from_warm_branch_yaw_deg": abs(np.degrees(wrapped_delta(candidate_base[2], base[2]))),
        "max_joint_step_deg_from_prior_q": float(delta.max()),
        "max_right_arm_step_deg": float(delta[right_slice].max()),
        "max_torso_step_deg": float(delta[torso_slice].max()),
        "max_left_arm_step_deg": float(delta[left_slice].max()),
        "joint_step_deg_from_prior_q": {names[int(selected[i])]: float(delta[i]) for i in range(len(selected))},
        "step_eligible_joint_10deg": bool(delta.max() <= 10.00001),
        "base_step_translation_mm_from_previous_candidate": base_translation_mm,
        "base_step_yaw_deg_from_previous_candidate": float(base_yaw_deg),
        "step_eligible_base_25mm_3deg": bool(base_translation_mm <= 25.00001 and base_yaw_deg <= 3.00001),
        "q_selected_rad": candidate_q.tolist(),
    })
    return read


def warm_branch(frame):
    base = poses["base"][frame].copy()
    q = poses["q"][frame].copy()
    result = readback(frame, base, q, q[selected])
    result.pop("q_selected_rad")
    previous_q = poses["q"][frame - 1, selected]
    previous_base = poses["base"][frame - 1]
    delta = np.degrees(np.abs(q[selected] - previous_q))
    base_translation_mm = float(np.linalg.norm(base[:2] - previous_base[:2]) * 1000.)
    base_yaw_deg = abs(np.degrees(wrapped_delta(base[2], previous_base[2])))
    right_slice = slice(0, len(arm))
    torso_slice = slice(len(arm), len(arm) + len(torso))
    left_slice = slice(len(arm) + len(torso), len(selected))
    result.update({
        "mode": "published_warm_start_branch",
        "frame": int(frame),
        "base_xyz_yaw": base.tolist(),
        "max_joint_step_deg": float(delta.max()),
        "max_right_arm_step_deg": float(delta[right_slice].max()),
        "max_torso_step_deg": float(delta[torso_slice].max()),
        "max_left_arm_step_deg": float(delta[left_slice].max()),
        "step_eligible_joint_10deg": bool(delta.max() <= 10.00001),
        "base_step_translation_mm_from_previous_warm_branch": base_translation_mm,
        "base_step_yaw_deg_from_previous_warm_branch": float(base_yaw_deg),
        "step_eligible_base_25mm_3deg": bool(base_translation_mm <= 25.00001 and base_yaw_deg <= 3.00001),
        # Match the eligibility tolerance so float32 noise does not add an interval.
        "minimum_joint_intervals_at_10deg": int(np.ceil(max(0., delta.max() - 1e-5) / 10.)),
        "minimum_base_xy_intervals_at_25mm": int(np.ceil(base_translation_mm / 25.)),
        "minimum_base_yaw_intervals_at_3deg": int(np.ceil(base_yaw_deg / 3.)),
        "minimum_base_intervals_at_25mm_3deg": int(max(np.ceil(base_translation_mm / 25.), np.ceil(base_yaw_deg / 3.))),
    })
    source = prior_rows[frame]
    for side, pos_key, ori_key in (("right", "right_fk_pos_mm", "right_fk_orientation_deg"),
                                   ("left", "left_fk_pos_mm", "left_fk_orientation_deg")):
        assert abs(result[side]["position_error_mm"] - float(source[pos_key])) < .02
        assert abs(result[side]["orientation_error_deg"] - float(source[ori_key])) < .03
    clearance_key = "B_body_support_proxy_clearance_mm" if "B_body_support_proxy_clearance_mm" in source else "body_proxy_clearance_mm"
    assert abs(result["body_support_proxy_clearance_mm"] - float(source[clearance_key])) < .15
    return result


def apply_common_evaluation(result):
    right = result["right"]
    left = result["left"]
    ratios = {
        "right_position": right["position_error_mm"] / float(position_gates[0]),
        "left_position": left["position_error_mm"] / float(position_gates[1]),
        "right_orientation": right["orientation_error_deg"] / float(orientation_gates[0]),
        "left_orientation": left["orientation_error_deg"] / float(orientation_gates[1]),
    }
    hands_pass = all(value <= 1.0 for value in ratios.values())
    clearance_pass = result["body_support_proxy_clearance_mm"] >= 0.0
    urdf_pass = all(result[side + "_min_URDF_margin_deg"] >= 0.0 for side in ("right", "torso", "left"))
    result["common_evaluation"] = {
        "per_frame_caps_from_two_station_window_gates": {
            "right_position_mm": float(position_gates[0]),
            "left_position_mm": float(position_gates[1]),
            "right_orientation_deg": float(orientation_gates[0]),
            "left_orientation_deg": float(orientation_gates[1]),
        },
        "normalized_error_ratios": ratios,
        "both_hands_pose_pass": hands_pass,
        "body_support_proxy_nonnegative": clearance_pass,
        "all_URDF_joint_margins_nonnegative": urdf_pass,
        "combined_pass": bool(hands_pass and clearance_pass and urdf_pass),
        "clearance_mm": result["body_support_proxy_clearance_mm"],
    }
    return result


def static_rank(result):
    evaluation = result["common_evaluation"]
    return (
        not evaluation["combined_pass"],
        max(evaluation["normalized_error_ratios"].values()),
        -evaluation["clearance_mm"],
        -min(result[side + "_min_URDF_margin_deg"] for side in ("right", "torso", "left")),
    )


summary = {
    "clip": "HOT3D 002078",
    "tested_frames": a.frames,
    "observed_both_hands": {str(frame): {
        "right": bool(load_trace["hand_observed"][frame]),
        "left": bool(load_trace["hand_observed_left"][frame]),
    } for frame in a.frames},
    "candidate_pose_input": str(poses_path.relative_to(repo)) if poses_path.is_relative_to(repo) else poses_path.name,
    "previous_q_provenance": "candidate_poses.npz q at the preceding frame is the recorded command plan; the Stage0 source trace has no robot joint-state telemetry",
    "common_gate_source": "two-station/after/selection.json gate caps; applied here as single-frame diagnostics",
    "inputs_sha256": hashes,
    "solver": {
        "existing_path": "pipeline/agent3/stage0/stage0_render.py::solve_facing_preflight -> pipeline/agent3/stage2/large_range_track.py::solve_wbc_track",
        "static_joint_limits": "original solver limits: URDF right arm/torso and bp._limits(left)",
        "both_hands_simultaneous": "right primary plus left secondary target in one shared solve",
        "w_pos": 42.0, "w_ori": 2.0, "n_rand": 4, "max_nfev": 70,
        "step_bound_deg": 10.0,
        "free_static_base_range_m": 0.35,
        "free_static_yaw_range_rad": 0.5,
        "same_station_static_base_range_m": 1e-8,
        "same_station_static_yaw_range_rad": 1e-8,
        "same_station_static_has_no_initial_state": True,
        "deterministic_seed_values": a.static_seeds,
        "collision_clearance": "same conservative torso/chassis to support proxy used by existing whole-body preflight; arm-arm self-clearance is not represented",
    },
    "results": {},
}
for frame in a.frames:
    previous_q = poses["q"][frame - 1, selected]
    if a.candidate_dir:
        step_limited = apply_common_evaluation(
            solve_static(frame, "step_limited_fixed_base", previous_q=previous_q, seed=0))
        seed_states = [
            ("prior_candidate_q", previous_q),
            ("current_candidate_q", poses["q"][frame, selected]),
            ("neutral_q", neutral),
            ("geometry_initial_q", free_seed),
        ]
        static_candidates = []
        for index, seed_value in enumerate(a.static_seeds):
            seed_name, seed_q = seed_states[index % len(seed_states)]
            candidate = solve_static(
                frame, "same_station_static", previous_q=previous_q,
                seed=seed_value, seed_q=seed_q)
            candidate["initial_seed_source"] = seed_name
            static_candidates.append(apply_common_evaluation(candidate))
        best_static = min(static_candidates, key=static_rank)
        summary["results"][str(frame)] = {
            "fixed_station_base_xyz_yaw": poses["base"][frame].tolist(),
            "prior_q_frame": int(poses["frames"][frame - 1]),
            "warm_start_branch": warm_branch(frame),
            "step_limited_fixed_base": step_limited,
            "same_station_static_seed_sweep": static_candidates,
            "best_same_station_static": best_static,
        }
    else:
        summary["results"][str(frame)] = {
            "warm_start_branch": warm_branch(frame),
            "step_limited_fixed_base": solve_static(frame, "step_limited_fixed_base", previous_q),
            "free_two_arm_static": solve_static(frame, "free_two_arm_static"),
        }

out_path = out / "bimanual_static.json"
out_path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
