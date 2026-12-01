#!/usr/bin/env python3
"""Staged fixed-base R1 reach scan using exact v5 support bounds and EF3R timing."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

REPO = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
sys.path.insert(0, str(REPO / "examples/456483158-mobile-grasp/scene_agile"))
import replay_paired_scene as rp

EXPECTED_SCENE_SHA = "adaffe33029a47cd569b6a6e3b03defa15bc1f7666e201e55dfa309a55addb57"
G4 = np.eye(4)
G4[:3, :3] = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]
EVENT_SUPPORT = {
    "first_grasp_closure": "table",
    "wooden_chair_release_start": "wood",
    "wooden_chair_regrasp": "wood",
    "white_chair_release_start": "white",
}
NODE_SUPPORT = {"table": "table_0", "wood": "wooden chair_0",
                "white": "white plastic chair_0"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def support_bounds(scene_path):
    scene = trimesh.load(scene_path, force="scene", process=False)
    nodes = set(scene.graph.nodes_geometry)
    result = {}
    for support, node in NODE_SUPPORT.items():
        if node not in nodes:
            raise ValueError(f"v5 scene is missing support node {node!r}")
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(transform)
        mesh.apply_transform(G4)
        bounds = mesh.bounds
        result[support] = bounds[:, :2].tolist()
    return result


def read_config(path):
    cfg = json.loads(Path(path).read_text())
    scene = Path(cfg["scene_glb"])
    if not scene.is_absolute():
        scene = (Path(path).resolve().parent / scene).resolve()
    actual = sha256(scene)
    if cfg.get("scene_sha256") != EXPECTED_SCENE_SHA or actual != EXPECTED_SCENE_SHA:
        raise ValueError(f"v5 scene hash mismatch: expected {EXPECTED_SCENE_SHA}, got {actual}")
    audit_path = Path(cfg["reviewed_source_windows_json"])
    audit = json.loads(audit_path.read_text())
    candidate_csv = audit_path.parent / "source_contact_candidates.csv"
    if sha256(candidate_csv) != audit["candidate_table_sha256"]:
        raise ValueError("EF3R contact candidate table no longer matches reviewed timing")
    if audit.get("verified_mesh_collision") is not False:
        raise ValueError("expected source-timing-only EF3R audit metadata")
    centers = cfg["bottle_centers_by_frame"]
    rotations = cfg.get("bottle_rotations_by_frame", {})
    local_offset = np.asarray(cfg["grasp_strip"]["pad_offset_local_m"], float)
    if local_offset.shape != (3,) or not np.isfinite(local_offset).all():
        raise ValueError("pad_offset_local_m must be a finite local 3-vector")
    clearance = float(cfg["stance_clearance_m"])
    if not np.isfinite(clearance) or clearance <= 0:
        raise ValueError("stance_clearance_m must be finite and positive")
    footprints = support_bounds(scene)
    events = []
    selected_events = set(cfg.get("scan_event_names", EVENT_SUPPORT))
    for event_name, event in audit["events"].items():
        support = EVENT_SUPPORT.get(event_name)
        if support is None or event_name not in selected_events:
            continue
        first, last = map(int, event["source_window_inclusive"])
        sample_frames = [int(cfg.get("sample_frames_by_event", {}).get(event_name, (first + last) // 2))]
        for frame in sample_frames:
            if not first <= frame <= last:
                raise ValueError(f"sample frame {frame} outside reviewed event {event_name}")
            key = str(frame)
            if key not in centers:
                raise ValueError(f"bottle_centers_by_frame is missing reviewed frame {frame}")
            center = np.asarray(centers[key], float)
            if center.shape != (3,) or not np.isfinite(center).all():
                raise ValueError(f"invalid bottle center at F{frame}")
            obj_R = np.asarray(rotations.get(key, np.eye(3)), float)
            if obj_R.shape != (3, 3) or not np.isfinite(obj_R).all():
                raise ValueError(f"invalid bottle rotation at F{frame}")
            events.append(dict(name=event_name, support=support, frame=frame,
                               center=center, object_R=obj_R))
    return scene, cfg, audit, local_offset, clearance, footprints, events


def stations_for(support, bounds, clearance, target):
    (xmin, ymin), (xmax, ymax) = map(np.asarray, bounds)
    cx, cy = (xmin + xmax) / 2., (ymin + ymax) / 2.
    return [
        ("north", cx, ymax + clearance),
        ("east", xmax + clearance, cy),
        ("south", cx, ymin - clearance),
        ("west", xmin - clearance, cy),
    ]


def candidate_rotation(approach, bearing):
    yaw = Rotation.from_euler("z", bearing)
    if approach == "topdown":
        return (yaw * Rotation.from_euler("y", 90, degrees=True)).as_matrix()
    return yaw.as_matrix()


def run_contact(robot, q0, arm, left, fingers, lim, ref_xy0,
                event, station, approach, local_offset):
    _, sx, sy = station
    yaw = np.arctan2(event["center"][1] - sy, event["center"][0] - sx)
    target_R = candidate_rotation(approach, yaw)
    base_yaw = yaw - np.pi / 2.0
    center = event["center"]
    pad_p = center + event["object_R"] @ local_offset
    target = [(pad_p, target_R)]
    ref = np.asarray([sx - ref_xy0[0], sy - ref_xy0[1]])
    robot.set_root_pose(rp.bp.se2_pose(ref[0], ref[1], base_yaw))
    robot.set_qpos(q0)
    torso_caps = np.deg2rad([9., 11., 13.])
    q_neutral = np.r_[lim[:6].mean(1), np.zeros(4)]
    base, q_plan, pe, oe = rp.lrt.solve_wbc_track(
        robot, "right", arm, lim, np.array([ref[0]]), np.array([ref[1]]),
        target, np.asarray([pad_p]), rp.bp.se2_pose, rp.bp._gripper_pad_fk,
        w_pos=42., w_ori=4., w_base=3., w_yaw=1., w_bcont=1.,
        w_cont=2., w_limit=.5, w_posture=.15, n_local=0, n_rand=0,
        max_nfev=70, initial_state=np.r_[0., 0., 0., q0[arm]], ref_yaw=np.array([base_yaw]), base_range=.0005,
        yaw_max=np.deg2rad(.1), base_step_max=.025, joint_step_max=10.,
        q_neutral=q_neutral, torso_pitch=torso_caps)
    margin = np.degrees(np.minimum(q_plan - lim[:, 0], lim[:, 1] - q_plan))
    torso = np.degrees(rp.lrt.torso_link_pitch(q_plan[:, 6:9]))
    return dict(base=base, q=q_plan, pe=pe, oe=oe, margin=margin, torso=torso,
                pad_p=pad_p, target_R=target_R, yaw=yaw, base_yaw=base_yaw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--survivors-file", type=Path,
                        help="second pass: newline-separated contact_id values selected from pass one")
    parser.add_argument("--approach-frames", type=int, choices=range(6, 11), default=8)
    args = parser.parse_args()
    scene, cfg, audit, local_offset, clearance, footprints, events = read_config(args.config)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    survivors = None
    if args.survivors_file:
        survivors = {line.strip() for line in args.survivors_file.read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#")}
        if not survivors:
            raise ValueError("survivors file is empty")

    # Build and initialize one R1 for every candidate; reset its state between solves.
    _, robot = rp._build_scene(planar_base=False)
    joints = robot.get_active_joints()
    ji = {j.get_name(): i for i, j in enumerate(joints)}
    arm = [ji[f"right_arm_joint{i+1}"] for i in range(6)]
    arm += [ji[f"torso_joint{i+1}"] for i in range(4)]
    left = [ji[f"left_arm_joint{i+1}"] for i in range(6)]
    fingers = [ji[f"right_gripper_finger_joint{i+1}"] for i in range(2)]
    lim = np.vstack((rp.bp._limits("right"),
                     [joints[i].get_limits()[0] for i in arm[6:]]))
    q0 = robot.get_qpos().copy()
    q0[left] = rp.rg.R1_LEFT_START
    q0[fingers] = .045
    ref_xy0 = np.asarray(rp.rg.R1_BASE_P, float)[:2]

    rows = []
    details = []
    for event in events:
        for station in stations_for(event["support"], footprints[event["support"]],
                                    clearance, event["center"]):
            for approach in ("topdown", "side"):
                sid = f"{event['name']}:{event['frame']}:{station[0]}:{approach}"
                if survivors is not None and sid not in survivors:
                    continue
                result = run_contact(robot, q0, arm, left, fingers, lim, ref_xy0,
                                     event, station, approach, local_offset)
                summary = {
                    "contact_id": sid, "event": event["name"], "source_frame": event["frame"],
                    "support": event["support"], "stance_side": station[0], "approach": approach,
                    "pad_azimuth_deg": float(np.degrees(result["yaw"])),
                    "base_yaw_offset_deg": float(np.degrees(result["base_yaw"])),
                    "position_error_mm": float(result["pe"][0]),
                    "orientation_error_deg": float(result["oe"][0]),
                    "min_joint_margin_deg": float(result["margin"].min()),
                    "torso_pitch_deg": np.asarray(result["torso"]).reshape(-1).tolist(),
                    "scene_sha256": sha256(scene),
                    "source_timing_provenance": "reviewed EF3R window; not mesh collision",
                    "pass_type": "contact" if survivors is None else "contact_and_approach",
                }
                if survivors is not None:
                    approach_target = result["pad_p"] - result["target_R"][:, 0] * .10
                    positions = np.linspace(approach_target, result["pad_p"],
                                            args.approach_frames)
                    targets = [(p, result["target_R"]) for p in positions]
                    ref = np.asarray([station[1] - ref_xy0[0],
                                      station[2] - ref_xy0[1]])
                    robot.set_root_pose(rp.bp.se2_pose(ref[0], ref[1], result["base_yaw"]))
                    robot.set_qpos(q0)
                    torso_caps = np.deg2rad([9., 11., 13.])
                    q_neutral = np.r_[lim[:6].mean(1), np.zeros(4)]
                    base, q_plan, pe, oe = rp.lrt.solve_wbc_track(
                        robot, "right", arm, lim, np.full(len(positions), ref[0]),
                        np.full(len(positions), ref[1]), targets, positions,
                        rp.bp.se2_pose, rp.bp._gripper_pad_fk,
                        w_pos=42., w_ori=4., w_base=3., w_yaw=1., w_bcont=1.,
                        w_cont=2., w_limit=.5, w_posture=.15, n_local=0,
                        n_rand=0, max_nfev=70, initial_state=np.r_[0., 0., 0., q0[arm]], ref_yaw=np.full(len(positions), result["base_yaw"]),
                        base_range=.0005, yaw_max=np.deg2rad(.1), base_step_max=.025,
                        joint_step_max=10., q_neutral=q_neutral, torso_pitch=torso_caps)
                    margin = np.degrees(np.minimum(q_plan - lim[:, 0], lim[:, 1] - q_plan))
                    torso = np.degrees(rp.lrt.torso_link_pitch(q_plan[:, 6:9]))
                    summary.update(
                        approach_frames=args.approach_frames,
                        approach_position_p95_mm=float(np.quantile(pe, .95)),
                        approach_position_max_mm=float(np.max(pe)),
                        approach_orientation_p95_deg=float(np.quantile(oe, .95)),
                        approach_orientation_max_deg=float(np.max(oe)),
                        approach_min_joint_margin_deg=float(margin.min()),
                        approach_torso_peak_abs_deg=np.max(np.abs(torso), axis=0).tolist())
                    details.append({"summary": summary, "approach_positions_m": positions.tolist(),
                                    "base_se2": base.tolist(), "arm_joint_targets": q_plan.tolist()})
                else:
                    details.append({"summary": summary})
                rows.append(summary)
                print(json.dumps(summary), flush=True)
    if survivors is not None:
        missing = survivors - {r["contact_id"] for r in rows}
        if missing:
            raise ValueError(f"unknown survivor IDs: {sorted(missing)}")
    with (out / "ik_scan.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "ik_scan.json").write_text(json.dumps({
        "scene_glb": str(scene), "scene_sha256": sha256(scene),
        "reviewed_source_windows": str(cfg["reviewed_source_windows_json"]),
        "source_window_provenance": audit["intended_use"],
        "solver": "existing R1 solve_wbc_track; one initialized robot reused",
        "physics_run": False, "rows": details,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
