#!/usr/bin/env python3
"""Check saved Stage 0.0 R1 IK against trace targets and physical pad geometry."""
import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SOURCE = ROOT / "outputs/experiments/registered-handoff-20261201.IRuyCNkY/regression/final-code/five.xm30zcK3"
DEFAULT_OUT = ROOT / "outputs/experiments/annotated-ab-20261201.ApsxqF/kinematic-axes/five"
CASES = ("456", "chairbottle", "ep4", "hoi4d", "hot3d")
ARM = tuple(f"right_arm_joint{i}" for i in range(1, 7))
TORSO = tuple(f"torso_joint{i}" for i in range(1, 5))
FINGERS = ("right_gripper_finger_joint1", "right_gripper_finger_joint2")
VECTORS = ("target_x_axis", "target_y_axis", "target_z_axis",
           "fk_x_axis", "fk_y_axis", "fk_z_axis", "target_jaw_axis",
           "fk_jaw_axis", "target_path", "fk_path")
POINTS = ("target_pad", "fk_pad", "target_pad_endpoint1", "target_pad_endpoint2",
          "fk_pad_endpoint1", "fk_pad_endpoint2")
SCALARS = [
    "case", "trace_row", "source_frame", "hand_observed", "hand_filled",
    "object_observed", "object_filled", "object_unavailable",
    "jaw_signed_axis_error_deg", "jaw_unordered_axis_error_deg",
    "target_approach_axis_error_deg", "ordered_endpoints_error_mm",
    "swapped_endpoints_error_mm", "pad_order_match",
    "frame_orientation_direct_deg", "frame_orientation_flip_x_deg",
    "frame_orientation_flip_y_deg", "frame_orientation_flip_z_deg",
    "best_frame_orientation_candidate", "target_path_step_m", "fk_path_step_m",
    "path_step_error_mm", "target_forward_to_target_path_deg",
    "fk_forward_to_fk_path_deg", "target_vs_fk_path_direction_error_deg",
    "target_fk_position_error_mm", "target_fk_orientation_error_deg",
    "prior_position_error_mm", "prior_orientation_error_deg",
    "prior_recovery_position_delta_mm", "prior_recovery_orientation_delta_deg",
    "trace_base_x_m", "trace_base_y_m", "trace_base_yaw_rad",
    "prior_base_ref_x_m", "prior_base_ref_y_m", "prior_base_ref_yaw_rad",
    "prior_base_fk_x_m", "prior_base_fk_y_m", "prior_base_fk_yaw_rad",
]
VEC_COLS = [f"{name}_trace_{coord}" for name in VECTORS for coord in ("x", "y", "z")]
POINT_COLS = [f"{name}_{coord}_m" for name in POINTS for coord in ("x", "y", "z")]
MATRIX_COLS = [f"{name}_m{r}{c}" for name in ("target_T", "fk_T") for r in range(4) for c in range(4)]
CSV_FIELDS = SCALARS + VEC_COLS + POINT_COLS + MATRIX_COLS

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def identity(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": digest(path), "size_bytes": path.stat().st_size}

def origin_matrix(node):
    origin = node.find("origin")
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
    if xyz.shape != (3,) or rpy.shape != (3,):
        raise ValueError("URDF origin must have three xyz and rpy entries")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T

def motion(joint_type, axis, value):
    T = np.eye(4)
    axis = np.asarray(axis, float)
    norm = float(np.linalg.norm(axis))
    if joint_type == "fixed":
        return T
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("invalid moving finger joint axis in URDF")
    axis /= norm
    if joint_type == "prismatic":
        T[:3, 3] = axis * value
    elif joint_type in ("revolute", "continuous"):
        T[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
    else:
        raise ValueError(f"unsupported finger joint type: {joint_type}")
    return T

def parse_pads(urdf):
    root = ET.parse(urdf).getroot()
    links = {node.get("name"): node for node in root.findall("link")}
    joints = {node.get("name"): node for node in root.findall("joint")}
    pads = []
    for index, name in enumerate(FINGERS, 1):
        joint = joints.get(name)
        if joint is None or joint.find("parent").get("link") != "right_gripper_link":
            raise ValueError(f"invalid R1 pad joint {name}")
        child = joint.find("child").get("link")
        collisions = links[child].findall("collision")
        box = collisions[0].find("./geometry/box") if len(collisions) == 1 else None
        size = np.fromstring(box.get("size", ""), sep=" ") if box is not None else np.zeros(0)
        axis_node = joint.find("axis")
        axis = np.fromstring(axis_node.get("xyz", "1 0 0"), sep=" ") if axis_node is not None else np.array([1., 0., 0.])
        if size.shape != (3,) or axis.shape != (3,):
            raise ValueError(f"{child} must have one box collision and a valid joint axis")
        pads.append({
            "joint": name, "link": child, "type": joint.get("type", "fixed"),
            "origin": origin_matrix(joint), "axis": axis,
            "collision": origin_matrix(collisions[0]), "size": size,
        })
    return pads

def load_trace(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: np.array(z[key]) for key in z.files}

def rotation_error(R0, R1):
    c = np.clip((np.trace(np.asarray(R0).T @ np.asarray(R1)) - 1.) / 2., -1., 1.)
    return float(np.degrees(np.arccos(c)))

def angle(a, b, unordered=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or min(na, nb) < 1e-12:
        return float("nan")
    dot = float(np.dot(a / na, b / nb))
    return float(np.degrees(np.arccos(np.clip(abs(dot) if unordered else dot, -1., 1.))))

def unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if math.isfinite(n) and n > 1e-12 else np.full(3, np.nan)

def vec(row, name, value):
    for axis, x in zip(("x", "y", "z"), value):
        row[f"{name}_trace_{axis}"] = float(x)

def point(row, name, value):
    for axis, x in zip(("x", "y", "z"), value):
        row[f"{name}_{axis}_m"] = float(x)

def physical_centers(robot, pads, grip, joint_indices):
    q = np.asarray(robot.get_qpos(), float)
    centers = []
    for pad in pads:
        if abs(q[joint_indices[pad["joint"]]] - grip[len(centers)]) > 1e-8:
            raise ValueError("SAPIEN finger state differs from frozen grip target")
        T = robot.find_link_by_name(pad["link"]).get_entity_pose().to_transformation_matrix()
        centers.append((T @ pad["collision"])[:3, 3])
    return np.asarray(centers)

def target_centers(target, grip, pad_fwd, pads):
    T_link = np.asarray(target, float).copy()
    T_link[:3, 3] -= T_link[:3, :3] @ np.array([pad_fwd, 0., 0.])
    out = []
    for i, pad in enumerate(pads):
        T_child = T_link @ pad["origin"] @ motion(pad["type"], pad["axis"], float(grip[i]))
        out.append((T_child @ pad["collision"])[:3, 3])
    return np.asarray(out)

def stat(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0, "median": None, "p95": None, "max": None}
    return {"count": int(len(values)), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95)), "max": float(values.max())}

def flag(trace, key, i):
    return ("true" if bool(trace[key][i]) else "false") if key in trace else ""

def verify_frame_ids(frames, old_rows, case):
    prior_frames = np.asarray([int(row["source_frame"]) for row in old_rows])
    if len(old_rows) != len(frames) or not np.array_equal(frames, prior_frames):
        raise ValueError(f"{case}: prior Stage0.0 frame rows do not align with trace")

def verify_package_hashes(package, manifest_case, case):
    pair_hash = digest(Path(package) / "paired_targets.npz")
    geometry_hash = digest(Path(package) / "geometry.json")
    expected = manifest_case.get("sha256", {})
    if pair_hash != expected.get("pair") or geometry_hash != expected.get("geometry"):
        raise ValueError(f"{case}: suite package hash mismatch")
    return pair_hash, geometry_hash

def self_check():
    assert np.isclose(angle([0., 1., 0.], [0., -1., 0.]), 180.)
    assert np.isclose(angle([0., 1., 0.], [0., -1., 0.], unordered=True), 0.)
    assert np.isclose(rotation_error(np.eye(3), np.eye(3)), 0.)
    with tempfile.TemporaryDirectory(prefix="stage0-kinematic-selfcheck-") as temp:
        package = Path(temp) / "package"
        package.mkdir()
        (package / "paired_targets.npz").write_bytes(b"negative-case pair")
        (package / "geometry.json").write_text("{}")
        bad_manifest = {"sha256": {"pair": "0" * 64, "geometry": "0" * 64}}
        try:
            verify_package_hashes(package, bad_manifest, "self-check")
        except ValueError:
            pass
        else:
            raise AssertionError("package identity mismatch was accepted")
    try:
        verify_frame_ids(np.array([127]), [{"source_frame": "128"}], "self-check")
    except ValueError:
        pass
    else:
        raise AssertionError("source frame row mismatch was accepted")
    print("self-check PASS: signed/unordered jaw axis; package hash mismatch rejected; frame mismatch rejected")

def analyze(case, manifest_case, trace_path, prior_path, robot, pads, joint_indices, pad_fwd):
    trace = load_trace(trace_path)
    required = ("src_frames", "T_world_pad", "base_se2", "grip", "hand_observed", "hand_filled",
                "object_observed", "object_filled", "object_unavailable")
    absent = [key for key in required if key not in trace]
    if absent:
        raise ValueError(f"{case}: trace is missing {absent}")
    frames = np.asarray(trace["src_frames"])
    target = np.asarray(trace["T_world_pad"], float)
    bases, grips = np.asarray(trace["base_se2"], float), np.asarray(trace["grip"], float)
    n = len(frames)
    if frames.dtype.kind not in "iu" or n < 1 or np.any(np.diff(frames) <= 0):
        raise ValueError(f"{case}: source frame IDs must be nonempty increasing integers")
    if target.shape != (n, 4, 4) or bases.shape != (n, 3) or grips.shape != (n, 2):
        raise ValueError(f"{case}: frozen trace target/base/grip shapes are invalid")
    if not (np.isfinite(target).all() and np.isfinite(bases).all() and np.isfinite(grips).all()):
        raise ValueError(f"{case}: frozen trace contains non-finite target/base/grip values")
    with Path(prior_path).open(newline="") as stream:
        old_rows = list(csv.DictReader(stream))
    verify_frame_ids(frames, old_rows, case)
    package = Path(trace_path).parent / "package"
    pair_hash, geometry_hash = verify_package_hashes(package, manifest_case, case)
    pair_ok = geometry_ok = True

    poses, actual_poses, target_pairs, fk_pairs, bases_used = [], [], [], [], []
    prior_pos, prior_ori, fk_pos, fk_ori = [], [], [], []
    for i, old in enumerate(old_rows):
        base = np.array([float(old["base_fk_x_m"]), float(old["base_fk_y_m"]), float(old["base_fk_yaw_rad"])])
        if not np.isfinite(base).all():
            raise ValueError(f"{case} row {i}: prior base FK is not finite")
        robot.set_root_pose(sapien.Pose(p=[base[0], base[1], 0.],
            q=[math.cos(base[2] / 2.), 0., 0., math.sin(base[2] / 2.)]))
        q = np.asarray(robot.get_qpos(), float).copy()
        for name in ARM + TORSO:
            q[joint_indices[name]] = float(old[name.replace("joint", "joint_") + "_rad"])
        for j, name in enumerate(FINGERS):
            q[joint_indices[name]] = float(grips[i, j])
        robot.set_qpos(q)
        link = robot.find_link_by_name("right_gripper_link").get_entity_pose().to_transformation_matrix()
        actual = link.copy()
        actual[:3, 3] += actual[:3, :3] @ np.array([pad_fwd, 0., 0.])
        pos = float(np.linalg.norm(actual[:3, 3] - target[i, :3, 3]) * 1000.)
        ori = rotation_error(target[i, :3, :3], actual[:3, :3])
        target_pairs.append(target_centers(target[i], grips[i], pad_fwd, pads))
        fk_pairs.append(physical_centers(robot, pads, grips[i], joint_indices))
        poses.append(target[i])
        actual_poses.append(actual)
        bases_used.append(base)
        prior_pos.append(float(old["pad_position_error_mm"]))
        prior_ori.append(float(old["pad_orientation_error_deg"]))
        fk_pos.append(pos)
        fk_ori.append(ori)

    poses, actual_poses = np.asarray(poses), np.asarray(actual_poses)
    target_pairs, fk_pairs = np.asarray(target_pairs), np.asarray(fk_pairs)
    fk_pos, fk_ori = np.asarray(fk_pos), np.asarray(fk_ori)
    prior_pos, prior_ori = np.asarray(prior_pos), np.asarray(prior_ori)
    rows, jaw_s, jaw_u, pair_order, pair_swap, path_err = [], [], [], [], [], []
    candidates_all = {key: [] for key in ("direct", "flip_x", "flip_y", "flip_z")}
    for i in range(n):
        T, F = poses[i], actual_poses[i]
        tj, fj = unit(T[:3, 1]), unit(fk_pairs[i, 1] - fk_pairs[i, 0])
        tx, fx = unit(T[:3, 0]), unit(F[:3, 0])
        signed, unordered, forward_error = angle(tj, fj), angle(tj, fj, True), angle(tx, fx)
        ordered = float(np.linalg.norm(fk_pairs[i] - target_pairs[i], axis=1).mean() * 1000.)
        swapped = float(np.linalg.norm(fk_pairs[i] - target_pairs[i][::-1], axis=1).mean() * 1000.)
        match = "ordered" if ordered + 1e-6 < swapped else "swapped" if swapped + 1e-6 < ordered else "ambiguous"
        candidates = {
            "direct": rotation_error(T[:3, :3], F[:3, :3]),
            "flip_x": rotation_error(T[:3, :3] @ np.diag([1., -1., -1.]), F[:3, :3]),
            "flip_y": rotation_error(T[:3, :3] @ np.diag([-1., 1., -1.]), F[:3, :3]),
            "flip_z": rotation_error(T[:3, :3] @ np.diag([-1., -1., 1.]), F[:3, :3]),
        }
        for key, value in candidates.items():
            candidates_all[key].append(value)
        td = poses[i, :3, 3] - poses[i - 1, :3, 3] if i else np.full(3, np.nan)
        fd = actual_poses[i, :3, 3] - actual_poses[i - 1, :3, 3] if i else np.full(3, np.nan)
        tstep = float(np.linalg.norm(td)) if np.isfinite(td).all() else float("nan")
        fstep = float(np.linalg.norm(fd)) if np.isfinite(fd).all() else float("nan")
        p_err = float(np.linalg.norm(fd - td) * 1000.) if i else float("nan")
        if i:
            path_err.append(p_err)
        row = {
            "case": case, "trace_row": i, "source_frame": int(frames[i]),
            "hand_observed": flag(trace, "hand_observed", i), "hand_filled": flag(trace, "hand_filled", i),
            "object_observed": flag(trace, "object_observed", i), "object_filled": flag(trace, "object_filled", i),
            "object_unavailable": flag(trace, "object_unavailable", i),
            "jaw_signed_axis_error_deg": signed, "jaw_unordered_axis_error_deg": unordered,
            "target_approach_axis_error_deg": forward_error,
            "ordered_endpoints_error_mm": ordered, "swapped_endpoints_error_mm": swapped,
            "pad_order_match": match, "frame_orientation_direct_deg": candidates["direct"],
            "frame_orientation_flip_x_deg": candidates["flip_x"],
            "frame_orientation_flip_y_deg": candidates["flip_y"],
            "frame_orientation_flip_z_deg": candidates["flip_z"],
            "best_frame_orientation_candidate": min(candidates, key=candidates.get),
            "target_path_step_m": tstep, "fk_path_step_m": fstep, "path_step_error_mm": p_err,
            "target_forward_to_target_path_deg": angle(tx, td) if i else float("nan"),
            "fk_forward_to_fk_path_deg": angle(fx, fd) if i else float("nan"),
            "target_vs_fk_path_direction_error_deg": angle(td, fd) if i else float("nan"),
            "target_fk_position_error_mm": fk_pos[i], "target_fk_orientation_error_deg": fk_ori[i],
            "prior_position_error_mm": prior_pos[i], "prior_orientation_error_deg": prior_ori[i],
            "prior_recovery_position_delta_mm": abs(fk_pos[i] - prior_pos[i]),
            "prior_recovery_orientation_delta_deg": abs(fk_ori[i] - prior_ori[i]),
            "trace_base_x_m": bases[i, 0], "trace_base_y_m": bases[i, 1], "trace_base_yaw_rad": bases[i, 2],
            "prior_base_ref_x_m": float(old_rows[i]["base_ref_x_m"]),
            "prior_base_ref_y_m": float(old_rows[i]["base_ref_y_m"]),
            "prior_base_ref_yaw_rad": float(old_rows[i]["base_ref_yaw_rad"]),
            "prior_base_fk_x_m": bases_used[i][0], "prior_base_fk_y_m": bases_used[i][1],
            "prior_base_fk_yaw_rad": bases_used[i][2],
        }
        for name, value in (("target_x_axis", T[:3, 0]), ("target_y_axis", T[:3, 1]),
                            ("target_z_axis", T[:3, 2]), ("fk_x_axis", F[:3, 0]),
                            ("fk_y_axis", F[:3, 1]), ("fk_z_axis", F[:3, 2]),
                            ("target_jaw_axis", tj), ("fk_jaw_axis", fj),
                            ("target_path", td), ("fk_path", fd)):
            vec(row, name, value)
        for name, value in (("target_pad", T[:3, 3]), ("fk_pad", F[:3, 3]),
                            ("target_pad_endpoint1", target_pairs[i, 0]),
                            ("target_pad_endpoint2", target_pairs[i, 1]),
                            ("fk_pad_endpoint1", fk_pairs[i, 0]), ("fk_pad_endpoint2", fk_pairs[i, 1])):
            point(row, name, value)
        for prefix, matrix in (("target_T", T), ("fk_T", F)):
            for r in range(4):
                for c in range(4):
                    row[f"{prefix}_m{r}{c}"] = float(matrix[r, c])
        rows.append(row)

    dp, do = np.abs(fk_pos - prior_pos), np.abs(fk_ori - prior_ori)
    recovery_ok = bool(np.all(dp <= 1e-3) and np.all(do <= 1e-3))
    counts = {key: sum(row["pad_order_match"] == key for row in rows)
              for key in ("ordered", "swapped", "ambiguous")}
    best_min = np.min(np.vstack(list(candidates_all.values())), axis=0)
    best_counts = {key: int(np.count_nonzero(np.asarray(vals) == best_min))
                   for key, vals in candidates_all.items()}
    return rows, {
        "frame_count": n, "source_frames": [int(frames[0]), int(frames[-1])],
        "trace_observation_flags": {key: int(np.count_nonzero(trace[key]))
            for key in ("hand_observed", "hand_filled", "object_observed", "object_filled", "object_unavailable")},
        "target_fk_position_error_mm": stat(fk_pos), "target_fk_orientation_error_deg": stat(fk_ori),
        "jaw_signed_axis_error_deg": stat([r["jaw_signed_axis_error_deg"] for r in rows]),
        "jaw_unordered_axis_error_deg": stat([r["jaw_unordered_axis_error_deg"] for r in rows]),
        "ordered_endpoint_error_mm": stat([r["ordered_endpoints_error_mm"] for r in rows]),
        "swapped_endpoint_error_mm": stat([r["swapped_endpoints_error_mm"] for r in rows]),
        "path_step_error_mm": stat(path_err), "pad_order_match_counts": counts,
        "best_frame_orientation_candidate_counts": best_counts,
        "prior_recovery_consistency": {
            "pass": recovery_ok, "position_delta_mm": stat(dp), "orientation_delta_deg": stat(do),
            "tolerance_mm": 1e-3, "tolerance_deg": 1e-3,
        },
        "suite_pair_hash_match": pair_ok, "suite_geometry_hash_match": geometry_ok,
        "diagnostic_only": "Source hand identity/side and source-camera/global registration are not inferred.",
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--self-check", action="store_true", help="run local axis and integrity negative checks")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return 0
    batch, out, repo = args.source.resolve(), args.out.resolve(), ROOT.resolve()
    suite_path = batch / "suite.json"
    suite = json.loads(suite_path.read_text())
    manifest = suite["manifest"]["cases"]
    if set(manifest) != set(CASES):
        raise ValueError(f"expected five cases {CASES}, got {tuple(manifest)}")
    sys.path.insert(0, str(repo / "pipeline/shared"))
    from cb_large_range_sim import _build_scene, bp, rg
    if Path(bp.R1_URDF).resolve() != Path(rg.R1_URDF).resolve():
        raise ValueError("Stage0 renderer and FK helper use different R1 URDF files")
    urdf = Path(rg.R1_URDF).resolve()
    pads = parse_pads(urdf)
    scene, robot = _build_scene()
    joint_indices = {j.get_name(): i for i, j in enumerate(robot.get_active_joints())}
    missing = [name for name in ARM + TORSO + FINGERS if name not in joint_indices]
    if missing:
        raise ValueError(f"R1 model lacks active joints {missing}")
    pad_fwd = float(rg.PAD_FWD)
    code = {
        "stage0_render": repo / "pipeline/agent3/stage0/stage0_render.py",
        "pad_fk_helper": repo / "pipeline/shared/bp14_dual_arm_sim.py",
        "shared_scene_loader": repo / "pipeline/shared/cb_large_range_sim.py",
        "robot_urdf": urdf, "check_script": Path(__file__).resolve(),
    }
    all_rows, results, file_hashes = [], {}, {}
    for case in CASES:
        item = manifest[case]
        trace_path = repo / item["stage0"]
        prior_path = batch / case / "preflight/stage0_0_frame_errors.csv"
        rows, result = analyze(case, item, trace_path, prior_path, robot, pads, joint_indices, pad_fwd)
        all_rows.extend(rows)
        results[case] = result
        package = repo / item["package"]
        trace_id, prior_id = identity(trace_path), identity(prior_path)
        pair_id, geometry_id = identity(package / "paired_targets.npz"), identity(package / "geometry.json")
        file_hashes[case] = {
            "target_file": {**trace_id, "key": "T_world_pad"},
            "base_input_file": {**trace_id, "key": "base_se2"},
            "finger_target_file": {**trace_id, "key": "grip"},
            "prior_base_and_arm_torso_joint_file": {
                **prior_id, "base_columns": ["base_fk_x_m", "base_fk_y_m", "base_fk_yaw_rad"],
                "joint_columns": list(ARM) + list(TORSO),
            },
            "prior_ik_error_file": {**prior_id, "error_columns": ["pad_position_error_mm", "pad_orientation_error_deg"]},
            "upstream_pair_reference": {**pair_id, "expected_sha256": item.get("sha256", {}).get("pair"),
                                        "matches_suite_manifest": result["suite_pair_hash_match"],
                                        "consumed_by_check": False},
            "geometry_reference": {**geometry_id, "expected_sha256": item.get("sha256", {}).get("geometry"),
                                   "matches_suite_manifest": result["suite_geometry_hash_match"],
                                   "consumed_by_check": False},
            "prior_stage0_metrics": identity(batch / case / "preflight/stage0_0_render_metrics.json"),
        }
    recovery_ok = all(x["prior_recovery_consistency"]["pass"] for x in results.values())
    package_ok = all(x["suite_pair_hash_match"] and x["suite_geometry_hash_match"] for x in results.values())
    gate = bool(len(results) == 5 and recovery_ok and package_ok)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "stage0_kinematic_axes_per_frame.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    hash_path = out / "stage0_kinematic_axes_input_hashes.json"
    hashes = {
        "schema_version": 1, "stage": "Stage0.0 kinematic-only diagnostic",
        "coordinate_frame": "stored trace coordinates from T_world_pad; source-camera/global registration is unverified",
        "promotion_file_roles": {
            "target": "stage0_trace.npz:T_world_pad",
            "base_input": "stage0_trace.npz:base_se2",
            "base_used_for_saved_ik": "preflight/stage0_0_frame_errors.csv:base_fk_*",
            "arm_torso_joint_solution": "preflight/stage0_0_frame_errors.csv:right_arm_joint_*_rad and torso_joint_*_rad",
            "finger_targets": "stage0_trace.npz:grip",
        },
        "shared_inputs": {name: identity(path) for name, path in code.items()},
        "suite_manifest": identity(suite_path), "cases": file_hashes,
    }
    hash_path.write_text(json.dumps(hashes, indent=2) + "\n")
    summary = {
        "schema_version": 1, "stage": "Stage0.0 kinematic-only diagnostic",
        "case_count": len(results), "frame_count": len(all_rows),
        "stage1_or_stage2_run": False, "physics_steps_run": False,
        "source_hand_side_or_world_inferred": False,
        "coordinate_frame": "stored trace coordinates; source-camera/global registration is unverified",
        "jaw_axis": {
            "signed": "physical finger-link 2 collision-box center minus finger-link 1 collision-box center",
            "unordered": "the same axis modulo sign",
            "R1_URDF": "finger joint 1 axis -Y, finger joint 2 axis +Y; gripper local +Y is joint1-to-joint2",
            "forward": "R1 gripper-link local +X",
            "finger_joint_axes_local": {pad["joint"]: pad["axis"].tolist() for pad in pads},
            "pad_collision_box_size_m_by_joint": {pad["joint"]: pad["size"].tolist() for pad in pads},
        },
        "integrity_gate": {
            "pass": gate, "five_cases_present": len(results) == 5,
            "suite_pair_and_geometry_hashes_match": package_ok,
            "recomputed_fk_matches_prior_stage0_errors": recovery_ok,
            "recovery_tolerance_mm": 1e-3, "recovery_tolerance_deg": 1e-3,
            "kinematic_performance_threshold_invented": False,
        },
        "cases": results,
        "outputs": {"per_frame_csv": str(csv_path), "input_hashes": str(hash_path)},
    }
    summary_path = out / "stage0_kinematic_axes_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    report_path = out / "stage0_kinematic_axes_REPORT.md"
    lines = [
        "# Stage 0.0 kinematic axes check", "",
        f"Integrity gate: **{'PASS' if gate else 'FAIL'}**. {len(results)} cases, {len(all_rows)} rows.",
        "",
        "Saved Stage 0.0 IK rows were recomputed against frozen trace matrices and physical R1 pad geometry. No physics steps, Stage 1, or Stage 2 were run. Values use stored trace coordinates; source-hand identity, physical side, and source-camera/global registration were not inferred.",
        "",
        "| Case | Frames | FK position median / p95 / max (mm) | FK orientation median / p95 / max (deg) | Jaw signed median / p95 (deg) | Jaw unordered median / p95 (deg) | Ordered / swapped / ambiguous | Recovery |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for case in CASES:
        x = results[case]
        p, o = x["target_fk_position_error_mm"], x["target_fk_orientation_error_deg"]
        js, ju = x["jaw_signed_axis_error_deg"], x["jaw_unordered_axis_error_deg"]
        c, r = x["pad_order_match_counts"], x["prior_recovery_consistency"]
        lines.append(
            f"| {case} | {x['frame_count']} | {p['median']:.3f} / {p['p95']:.3f} / {p['max']:.3f} | "
            f"{o['median']:.3f} / {o['p95']:.3f} / {o['max']:.3f} | {js['median']:.3f} / {js['p95']:.3f} | "
            f"{ju['median']:.3f} / {ju['p95']:.3f} | {c['ordered']} / {c['swapped']} / {c['ambiguous']} | "
            f"{'PASS' if r['pass'] else 'FAIL'} (max recovery delta {r['position_delta_mm']['max']:.6f} mm, "
            f"{r['orientation_delta_deg']['max']:.6f} deg) |"
        )
    lines.extend(["", f"Per-frame data: [CSV]({csv_path.name}). Input identities: [hashes]({hash_path.name}).", ""])
    report_path.write_text("\n".join(lines))
    print(f"gate={'PASS' if gate else 'FAIL'} cases={len(results)} frames={len(all_rows)}")
    print(f"report={report_path}")
    print(f"csv={csv_path}")
    print(f"hashes={hash_path}")
    for case, x in results.items():
        p, o, r = x["target_fk_position_error_mm"], x["target_fk_orientation_error_deg"], x["prior_recovery_consistency"]
        print(f"{case}: n={x['frame_count']} pos_mm={p['median']:.3f}/{p['p95']:.3f}/{p['max']:.3f} "
              f"ori_deg={o['median']:.3f}/{o['p95']:.3f}/{o['max']:.3f} "
              f"jaw_signed_p95={x['jaw_signed_axis_error_deg']['p95']:.3f} "
              f"jaw_unordered_p95={x['jaw_unordered_axis_error_deg']['p95']:.3f} "
              f"recovery={'PASS' if r['pass'] else 'FAIL'}")
    return 0 if gate else 1

if __name__ == "__main__":
    try:
        import sapien.core as sapien
        raise SystemExit(main())
    except Exception as exc:
        print(f"stage0_kinematic_axes: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise

