"""Bidirectional neighbor-bounded full-pose IK for the frozen dense R1 pair."""
import argparse
import csv
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "outputs/experiments/observed-hand-object-20261204"
PACKAGE = EXPERIMENT / "bimanual-dense-package-v2"
COMPARATOR = EXPERIMENT / "preflight-bimanual-dense-preposition"
OUT = EXPERIMENT / "neighbor-ik"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return {"n": int(len(values)),
            "p95": float(np.percentile(values, 95)) if len(values) else None,
            "max": float(values.max()) if len(values) else None}


def error_metrics(target, actual, valid):
    position = np.full(len(target), np.nan)
    rotation = np.full(len(target), np.nan)
    position[valid] = 1000. * np.linalg.norm(
        target[valid, :3, 3] - actual[valid, :3, 3], axis=1)
    rotation[valid] = np.degrees(Rotation.from_matrix(
        np.swapaxes(target[valid, :3, :3], 1, 2) @ actual[valid, :3, :3]).magnitude())
    return position, rotation


def wrapped_steps(yaw):
    delta = np.diff(yaw)
    return np.abs(np.degrees(np.arctan2(np.sin(delta), np.cos(delta))))


def run_variant(out, mode, scene, robot, render, pair, old, selected, names, fingers,
                left_fingers, valid_left, targets, start, limits, links, pad_fwd):
    n = len(pair["src_frames"])
    base_ref, q_ref = start[:, :3], start[:, 3:]
    start_row = np.c_[base_ref, q_ref]
    step_bound = np.r_[0.025 / np.sqrt(2.), 0.025 / np.sqrt(2.),
                       np.deg2rad(3.), np.repeat(np.deg2rad(10.), len(selected))]
    absolute_lo = np.c_[base_ref - [0.15, 0.15, 0.52],
                        np.broadcast_to(limits[:, 0], (n, len(selected)))]
    absolute_hi = np.c_[base_ref + [0.15, 0.15, 0.52],
                        np.broadcast_to(limits[:, 1], (n, len(selected)))]

    q_rows = old["q_fk"].copy()
    q_rows[:, selected] = q_ref
    q_rows[:, fingers] = pair["grip"]
    if "grip_left" in pair:
        for row in np.flatnonzero(valid_left):
            q_rows[row, left_fingers] = pair["grip_left"][row]

    def forward(x, row):
        robot.set_root_pose(render["base_pose"](*x[:3]))
        q = q_rows[row].copy()
        q[selected] = x[3:]
        robot.set_qpos(q)
        matrices = np.stack([
            link.get_entity_pose().to_transformation_matrix() for link in links
        ]).astype(float)
        matrices[:, :3, 3] += matrices[:, :3, 0] * pad_fwd
        return matrices

    def residual(x, row, target, side_scale, ref, previous):
        pose = forward(x, row)
        if mode == "normalized":
            task_pos = (pose[:, :3, 3] - target[:, :3, 3]) / 0.030
            task_rot = Rotation.from_matrix(
                np.swapaxes(target[:, :3, :3], 1, 2) @ pose[:, :3, :3]
            ).as_rotvec() / np.deg2rad(12.)
            task = np.r_[(task_pos * side_scale[:, None]).ravel(),
                         (task_rot * side_scale[:, None]).ravel()]
        else:
            task_pos = 42. * (pose[:, :3, 3] - target[:, :3, 3])
            task_rot = 2. * (pose[:, :3, :3] - target[:, :3, :3])
            task = np.r_[(task_pos * side_scale[:, None]).ravel(),
                         (task_rot * side_scale[:, None, None]).ravel()]
        continuity_ref = ref if previous is None else previous
        return np.r_[task, 0.15 * (x[:3] - base_ref[row]),
                     0.05 * (x[3:] - ref[3:]),
                     0.20 * (x - continuity_ref)]

    def solve(order, seam=None):
        path = np.empty_like(start_row)
        previous = None
        for row in order:
            lo, hi = absolute_lo[row].copy(), absolute_hi[row].copy()
            if previous is not None:
                lo = np.maximum(lo, previous - step_bound)
                hi = np.minimum(hi, previous + step_bound)
            target = targets[row].copy()
            if not valid_left[row]:
                target[1] = targets[np.flatnonzero(valid_left)[0], 1]
            side_scale = np.array([1., 1. if valid_left[row] else 0.3])
            ref = start_row[row] if seam is None else seam[row]

            def f(x):
                return residual(x, row, target, side_scale, ref, previous)

            def jac(x):
                value = f(x)
                h = 2e-5
                return np.column_stack([
                    (f(x + delta) - value) / h for delta in h * np.eye(len(x))
                ])

            seeds = [ref if previous is None else previous]
            if seam is not None and previous is not None:
                seeds.append(ref)
            solves = [least_squares(
                f, np.clip(seed, lo + 1e-9, hi - 1e-9), jac=jac, bounds=(lo, hi),
                max_nfev=18, ftol=0.001, xtol=0.001) for seed in seeds]
            previous = path[row] = min(solves, key=lambda result: result.cost).x
        return path

    reverse = solve(range(n - 1, -1, -1))
    candidate = solve(range(n), seam=reverse)
    actual = np.stack([forward(candidate[row], row) for row in range(n)])
    valid_right = np.asarray(pair["right_pad_valid"], bool)
    pos_r, rot_r = error_metrics(targets[:, 0], actual[:, 0], valid_right)
    pos_l, rot_l = error_metrics(targets[:, 1], actual[:, 1], valid_left)
    joint_step = np.max(np.abs(np.diff(candidate[:, 3:], axis=0)), axis=1)
    base_step_mm = np.linalg.norm(np.diff(candidate[:, :2], axis=0), axis=1) * 1000.
    yaw_step_deg = wrapped_steps(candidate[:, 2])
    baseline_pos_r, baseline_rot_r = error_metrics(
        targets[:, 0], old["T_world_fk_pad"][:, 0], valid_right)
    baseline_pos_l, baseline_rot_l = error_metrics(
        targets[:, 1], old["T_world_fk_pad"][:, 1], valid_left)
    metrics_r = {"position_mm": stats(pos_r), "orientation_deg": stats(rot_r)}
    metrics_l = {"position_mm": stats(pos_l), "orientation_deg": stats(rot_l)}
    steps = {
        "joint_step_deg": stats(np.degrees(joint_step)),
        "base_translation_step_mm": stats(base_step_mm),
        "base_yaw_step_deg": stats(yaw_step_deg),
        "pass": bool(np.max(np.degrees(joint_step), initial=0.) <= 10. + 1e-6
                      and np.max(base_step_mm, initial=0.) <= 25. + 1e-6
                      and np.max(yaw_step_deg, initial=0.) <= 3. + 1e-6),
    }
    q_out = q_rows.copy()
    q_out[:, selected] = candidate[:, 3:]
    prefix = "continuous_ik" if mode == "normalized" else "structural_only"
    npz_path, csv_path, json_path = (out / f"{prefix}.npz", out / f"{prefix}.csv",
                                     out / f"{prefix}.json")
    collision_path = out / f"{prefix}_collision_poses.npz"
    for path in (npz_path, csv_path, json_path, collision_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    np.savez_compressed(
        npz_path, source_frames=pair["src_frames"], pair_sha256=np.array(sha256(PACKAGE / "paired_targets.npz")),
        trace_sha256=np.array(sha256(PACKAGE / "stage0_trace.npz")),
        base_world_se2=candidate[:, :3], q_fk=q_out, joint_names=np.asarray(names),
        T_world_fk_pad=actual, T_world_target_pad_right=pair["T_world_pad"],
        T_world_target_pad_left=pair["T_world_pad_left"], T_world_object=pair["T_world_object"],
        right_target_valid=valid_right, left_target_valid=valid_left,
        left_preposition_only=~valid_left & (np.arange(n) < np.flatnonzero(valid_left)[0]),
        original_source_frame=pair["original_source_frame"], is_interpolated=pair["is_interpolated"],
        grip=pair["grip"], q_selected_rad=candidate[:, 3:],
        reverse_base_world_se2=reverse[::-1, :3], reverse_q_selected_rad=reverse[::-1, 3:],
        right_position_error_mm=pos_r, right_orientation_error_deg=rot_r,
        left_position_error_mm=pos_l, left_orientation_error_deg=rot_l,
        joint_step_rad=np.r_[np.nan, joint_step], base_step_mm=np.r_[np.nan, base_step_mm],
        base_yaw_step_deg=np.r_[np.nan, yaw_step_deg])
    np.savez_compressed(collision_path, frames=pair["src_frames"], base=candidate[:, :3],
                        q=q_out, joint_names=np.asarray(names))
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["row", "source_frame", "original_source_frame", "interpolated",
                         "right_position_mm", "right_orientation_deg", "left_valid",
                         "left_position_mm", "left_orientation_deg", "joint_step_deg",
                         "base_step_mm", "base_yaw_step_deg", "max_joint_delta_vs_comparator_deg"])
        writer.writerows([row, int(pair["src_frames"][row]), float(pair["original_source_frame"][row]),
                          int(pair["is_interpolated"][row]), pos_r[row], rot_r[row],
                          int(valid_left[row]), pos_l[row], rot_l[row],
                          np.nan if row == 0 else np.degrees(joint_step[row - 1]),
                          np.nan if row == 0 else base_step_mm[row - 1],
                          np.nan if row == 0 else yaw_step_deg[row - 1],
                          np.degrees(np.max(np.abs(candidate[row, 3:] - q_ref[row])))]
                         for row in range(n))
    report = {
        "status": "pending_collision_audit",
        "kind": "reverse_seeded_neighbor_bounded_bimanual_ik",
        "objective": mode,
        "timeline": {"rows": n, "source_frames_first_last": [int(pair["src_frames"][0]),
                                                                  int(pair["src_frames"][-1])],
                     "left_target_valid_rows": int(valid_left.sum()),
                     "left_preposition_only_rows": int(np.count_nonzero(~valid_left & (np.arange(n) < np.flatnonzero(valid_left)[0])))},
        "limits": {"joint_step_deg": 10., "base_translation_step_mm": 25.,
                   "base_yaw_step_deg": 3., "base_search_about_comparator_mm": 150.,
                   "base_yaw_search_about_comparator_deg": float(np.degrees(.52))},
        "right": metrics_r, "left": metrics_l, "steps": steps,
        "collision_audit": {"status": "pending",
                            "input": str(collision_path),
                            "coverage": "Full robot/self/support check is run separately with audit_self_collision.py."},
        "comparator": {"right_position_mm": stats(baseline_pos_r),
                       "right_orientation_deg": stats(baseline_rot_r),
                       "left_position_mm": stats(baseline_pos_l),
                       "left_orientation_deg": stats(baseline_rot_l)},
        "artifacts": {"npz": str(npz_path), "csv": str(csv_path),
                      "collision_poses": str(collision_path), "report": str(json_path)},
    }
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("normalized", "structural-only"), default="normalized")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pair_path, trace_path = PACKAGE / "paired_targets.npz", PACKAGE / "stage0_trace.npz"
    geometry_path = PACKAGE / "geometry.json"
    initial_hashes = {path: sha256(path) for path in
                      (pair_path, trace_path, geometry_path, PACKAGE / "generated_cylinder.obj")}
    manifest = json.loads((PACKAGE / "agile_pair_manifest.json").read_text())
    if initial_hashes[pair_path] != manifest["pair_sha256"] or \
            initial_hashes[trace_path] != manifest["stage0_sha256"]:
        raise ValueError("frozen pair/trace digest does not match its manifest")
    with np.load(pair_path, allow_pickle=False) as z:
        pair = {key: z[key] for key in z.files}
    with np.load(trace_path, allow_pickle=False) as z:
        trace = {key: z[key] for key in z.files}
    np.testing.assert_array_equal(pair["src_frames"], trace["src_frames"])
    np.testing.assert_allclose(pair["T_world_pad"], trace["T_world_pad"], rtol=0., atol=0.)
    np.testing.assert_allclose(pair["T_world_object"], trace["T_world_object"], rtol=0., atol=0.)
    if len(pair["src_frames"]) != 299:
        raise ValueError("expected the frozen 299-row control timeline")
    with np.load(COMPARATOR / "stage0_0_pose_readback.npz", allow_pickle=False) as z:
        old = {key: z[key] for key in z.files}
    if str(old["pair_sha256"]) != manifest["pair_sha256"]:
        raise ValueError("comparator readback is not from the frozen pair")

    render = runpy.run_path(str(ROOT / "pipeline/agent3/stage0/stage0_render.py"))
    scene, robot = render["_build_scene"]()
    arm, torso, fingers, left = render["build_joint_indices"](robot)
    joints = robot.get_active_joints()
    names = [joint.get_name() for joint in joints]
    selected = list(arm + torso + left)
    limits = np.asarray([joints[i].get_limits()[0] for i in selected])
    old_names = [str(name) for name in old["joint_names"]]
    old_indices = [old_names.index(names[i]) for i in selected]
    base = np.asarray(old["base_world_se2"], float).copy()
    qsel = np.asarray(old["q_fk"][:, old_indices], float)
    start = np.c_[base, qsel]
    valid_left = np.asarray(pair["left_pad_valid"], bool)
    targets = np.stack((pair["T_world_pad"], pair["T_world_pad_left"]), axis=1)
    target_seen = np.flatnonzero(valid_left & pair["hand_observed_left"])
    if not len(target_seen):
        raise ValueError("frozen pair has no observed left-hand target")
    first_seen = int(target_seen[0])
    preposition = np.arange(len(valid_left)) < first_seen
    for row in np.flatnonzero(preposition & ~valid_left):
        targets[row, 1] = targets[first_seen, 1]
    left_names = {joint.get_name(): i for i, joint in enumerate(joints)}
    left_fingers = [left_names[f"left_gripper_finger_joint{i}"] for i in (1, 2)]
    links = [robot.find_link_by_name(side + "_gripper_link") for side in ("right", "left")]
    if any(link is None for link in links):
        raise ValueError("R1 gripper links are missing")
    pad_fwd = render["rg"].PAD_FWD
    # Keep forward() bound to the source row's gripper state.
    run_variant(args.out, args.mode, scene, robot, render, pair, old, selected, names, fingers,
                left_fingers, valid_left, targets, start, limits, links, pad_fwd)
    if any(sha256(path) != value for path, value in initial_hashes.items()):
        raise RuntimeError("a frozen input changed during the experiment")


if __name__ == "__main__":
    main()
