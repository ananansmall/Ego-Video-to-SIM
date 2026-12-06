#!/usr/bin/env python3
"""Package the synthetic front-to-rear cup trajectory for the public R1 replay."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def retarget_observed_hand(source, repo):
    """Generate a pair reference from landmarks, with an internally planned approach."""
    sys.path[:0] = [str(repo/"pipeline/agent3/stage0"),
                    str(repo/"pipeline/agent3/test/cup_tables")]
    from hand_landmark_retarget import fingertip_grasp_reference
    from widen_fixture import joint_space_bridge, STANDBY_RIGHT_RAD

    if str(source["hand_side"]) != "right" or str(source["frame"]) != "world_xyz_m":
        raise ValueError("cup hand observations must be right-hand landmarks in metric world coordinates")
    pad, aperture = fingertip_grasp_reference(source)
    obj = np.asarray(source["T_world_object"], dtype=float)
    phase = np.asarray(source["phase"]).astype(str)
    if obj.shape != pad.shape or phase.shape != (len(pad),):
        raise ValueError("hand, object and contact phases must share the source clock")
    turn = np.flatnonzero(phase == "turn")
    if len(turn) < 2 or turn[0] == 0 or turn[-1] == len(phase)-1:
        raise ValueError("observations need pickup, carry and placement phases")

    # This fixture chooses the standoff in metres, then derives station yaw and
    # transport reference from the observed palm direction and carried object.
    forward = pad[:, :2, 0]
    length = np.linalg.norm(forward, axis=1)
    if np.any(length < 1e-6):
        raise ValueError("a horizontal approach axis is required for this two-table fixture")
    direction = forward / length[:,None]
    heading = np.unwrap(np.arctan2(direction[:,1], direction[:,0]))
    base = np.column_stack((obj[:, :2, 3]-.65*direction, heading))
    base[:turn[0]] = base[0]
    base[turn[-1]+1:] = base[-1]
    approach = joint_space_bridge(pad[0], base[0])
    lead = len(approach)
    source_rows = np.r_[np.full(lead, -1), np.arange(len(phase))]
    return (
        np.concatenate((approach, pad)),
        np.concatenate((np.repeat(obj[:1], lead, axis=0), obj)),
        np.concatenate((np.repeat(base[:1], lead, axis=0), base)),
        np.r_[np.repeat(aperture[0], lead), aperture],
        np.r_[np.full(lead, "approach"), phase],
        STANDBY_RIGHT_RAD,
        source_rows,
    )


def main():
    repo = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("--hand-input", type=Path,
                        help="Require 3D world-metric landmarks and derive pad/route targets")
    args = parser.parse_args()
    fixture = args.fixture.resolve()
    package = args.package.resolve()
    geometry_path = fixture / "geometry.json"
    targets_path = args.hand_input.resolve() if args.hand_input else fixture / "hand_targets.npz"
    for path in (geometry_path, targets_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if package.exists():
        raise FileExistsError(f"refusing to overwrite test package: {package}")

    geometry = json.loads(geometry_path.read_text())
    objects = geometry.get("objects", {})
    supports = geometry.get("supports", {})
    if len(objects) != 1 or not {"table_front", "table_rear"} <= set(supports):
        raise ValueError("fixture must describe one cup and table_front/table_rear")
    object_id = next(iter(objects))
    input_kind = "authored_pad_waypoints"
    source_fields = {}
    with np.load(targets_path, allow_pickle=False) as source:
        fps = float(np.asarray(source["video_fps"]).item())
        if args.hand_input:
            forbidden = {"T_world_pad", "base_reference_se2", "grip_aperture_m",
                         "right_start_rad", "qpos", "arm_joints_rad"}
            if forbidden.intersection(source.files):
                raise ValueError("hand input must not contain robot references or joint commands")
            pad, obj, base, aperture, phase, right_start, source_rows = retarget_observed_hand(source, repo)
            source_fields["hand_source_row"] = source_rows
            input_kind = "metric_3d_hand_landmarks"
        else:
            pad = np.asarray(source["T_world_pad"], dtype=float)
            obj = np.asarray(source["T_world_object"], dtype=float)
            base = np.asarray(source["base_reference_se2"], dtype=float)
            aperture = np.asarray(source["grip_aperture_m"], dtype=float)
            phase = np.asarray(source["phase"]).astype(str)
            right_start = source.get("right_start_rad")
    n = len(phase)
    if (n < 2 or pad.shape != (n, 4, 4) or obj.shape != pad.shape
            or base.shape != (n, 3) or aperture.shape != (n,)
            or not np.isfinite(pad).all() or not np.isfinite(obj).all()
            or not np.isfinite(base).all() or not np.isfinite(aperture).all()
            or not np.isfinite(fps) or fps <= 0):
        raise ValueError("fixture hand targets have invalid shapes or values")
    close = np.flatnonzero(np.diff(aperture / 2) < -.002) + 1
    opened = np.flatnonzero(np.diff(aperture / 2) > .002) + 1
    rear = np.flatnonzero(np.isin(phase, ("lower", "support", "open", "withdraw")))
    turns = np.flatnonzero(phase == "turn")
    if not len(close) or not len(opened) or not len(rear) or not len(turns):
        raise ValueError("fixture needs close, turn, lower/support and open phases")
    close_frame, release_frame, rear_frame = int(close[0]), int(opened[0]), int(rear[0])
    if not (close_frame < release_frame < n and turns[0] < rear_frame < release_frame):
        raise ValueError("fixture phase order is not front grasp, turn, rear placement")
    grip = np.repeat((aperture / 2)[:, None], 2, axis=1)
    states = np.where(np.arange(n) < close_frame, 0,
                      np.where(np.arange(n) < release_frame, 1, 2)).astype(np.int8)
    phase_names = list(dict.fromkeys(phase.tolist()))
    phase_id = np.array([phase_names.index(name) for name in phase], dtype=np.int8)
    support_ids = np.where(np.arange(n) < rear_frame, "table_front", "table_rear")
    frames = np.arange(n, dtype=np.int64)
    package.mkdir(parents=True)
    (package / "assets").mkdir()
    asset_hashes = {}
    for field in ("mesh", "collision_mesh", "visual_mesh", "texture"):
        name = objects[object_id].get(field)
        if not name:
            continue
        source = Path(name)
        if not source.is_absolute():
            source = fixture / source
        source = source.resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        target = package / "assets" / source.name
        if target.exists() and sha256(target) != sha256(source):
            target = package / "assets" / f"{sha256(source)[:12]}-{source.name}"
        if not target.exists():
            shutil.copy2(source, target)
        objects[object_id][field] = target.relative_to(package).as_posix()
        asset_hashes[objects[object_id][field]] = sha256(target)

    pair_path = package / "paired_targets.npz"
    np.savez_compressed(
        pair_path, src_frames=frames, video_fps=np.asarray(fps),
        grip_states=states, grip=grip, T_world_pad=pad, T_world_object=obj,
        object_ids=np.full(n, object_id), support_ids=support_ids,
        base_reference_se2=base, base_yaw_convention=np.asarray("world"),
        phase_id=phase_id, phase=phase, **source_fields,
    )

    sys.path[:0] = [str(repo / "pipeline/shared"), str(repo / "pipeline/agent3/stage2")]
    from cb_large_range_sim import _build_scene, bp
    _, robot = _build_scene(planar_base=True)
    active = robot.get_active_joints()
    joint_names = [joint.get_name() for joint in active]
    q = robot.get_qpos()
    arm_names = [f"right_arm_joint{i}" for i in range(1, 7)] + [f"torso_joint{i}" for i in range(1, 5)]
    arm_indices = np.array([joint_names.index(name) for name in arm_names], dtype=np.int32)
    jaw_indices = np.array([joint_names.index(f"right_gripper_finger_joint{i}") for i in (1, 2)],
                           dtype=np.int32)
    standby = {}
    if right_start is not None:
        q[arm_indices[:6]] = right_start
        standby["parked_left_rad"] = right_start * [-1, 1, 1, -1, -1, -1]
    seed_path = package / "execution_seed.npz"
    np.savez_compressed(
        seed_path, source_frames=frames, base_world_se2=base,
        arm_joints_rad=np.broadcast_to(q[arm_indices], (n, 10)).copy(),
        active_joint_names=np.asarray(joint_names),
        arm_joint_indices=arm_indices, jaw_joint_indices=jaw_indices, **standby,
    )
    pair_hash = sha256(pair_path)
    seed_hash = sha256(seed_path)
    robot_hash = sha256(bp.R1_URDF)
    closed_width = float(grip[close_frame:release_frame].min())
    open_width = float(grip[:close_frame].max())
    geometry["provenance"] = {
        "synthetic_fixture": "cup_tables",
        "fixture_geometry_sha256": sha256(geometry_path),
        "fixture_hand_targets_sha256": sha256(targets_path),
        "robot_urdf_sha256": robot_hash,
        "source_video_sha256": None,
        "stage0_sha256": None,
    }
    if args.hand_input:
        geometry["provenance"]["hand_mapping"] = dict(
            input_kind=input_kind, hand_sha256=sha256(targets_path), hand_rows=int((source_rows >= 0).sum()),
            planned_approach_rows=int((source_rows < 0).sum()))
    (package / "geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")
    manifest = {
        "pair_sha256": pair_hash,
        "source_video_sha256": None,
        "stage0_sha256": None,
        "phase_labels": {str(i): name for i, name in enumerate(phase_names)},
        "windows": [{
            "window_id": "synthetic_front_grasp",
            "kind": "grasp",
            "source_frames": [close_frame, int(turns[0]) - 1],
            "corridor": False,
            "provenance": "synthetic hand target; contact must be measured by R1 physics",
        }],
        "execution_handoff": {
            "pair_sha256": pair_hash,
            "stage0_sha256": None,
            "seed_sha256": seed_hash,
            "object_id": object_id,
            "target_support": "table_rear",
            "grasp_frame": close_frame,
            "release_frame": release_frame,
            "closed_width_m": closed_width,
            "open_width_m": open_width,
            "anchor_source": "fixture_hand_target",
        },
        "provenance": {
            "synthetic_source": targets_path.name if args.hand_input else str(targets_path),
            "input_kind": input_kind,
            "fixture_geometry_sha256": sha256(geometry_path),
            "fixture_hand_targets_sha256": sha256(targets_path),
            "robot_urdf_sha256": robot_hash,
            "package_asset_sha256": asset_hashes,
            "physical_hold_claimed": False,
        },
    }
    (package / "agile_pair_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "package": str(package), "rows": n, "fps": fps,
        "input_kind": input_kind, "source_input_sha256": sha256(targets_path),
        "phase_labels": phase_names, "close_frame": close_frame,
        "release_frame": release_frame, "rear_support_from": rear_frame,
        "grip_width_per_jaw_m": [float(grip.min()), float(grip.max())],
        "base_yaw_delta_rad": float(base[-1, 2] - base[0, 2]),
        "pair_sha256": pair_hash, "seed_sha256": seed_hash,
        "geometry_sha256": sha256(package / "geometry.json"),
        "asset_sha256": asset_hashes, "robot_urdf_sha256": robot_hash,
    }, indent=2))


if __name__ == "__main__":
    main()
