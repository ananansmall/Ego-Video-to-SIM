#!/usr/bin/env python3
"""Independently replay the exact 250 Hz R1 joint drives captured by Stage 2."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "pipeline/shared"), str(ROOT / "pipeline/agent3/stage0"),
                str(ROOT / "pipeline/agent3/stage2")]
import replay_multicontact as r1


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_arrays(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(str(a.dtype).encode())
        h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def _load_hdf5_capture(path, keys):
    import h5py

    with h5py.File(path, "r") as file:
        episode = file.get("issued_drives", file)
        if episode is not file and (file.attrs.get("trace_sha256") != episode.attrs.get("source_trace_sha256")
                                    or file.attrs.get("pair_sha256") != episode.attrs.get("pair_sha256")):
            raise ValueError("attached drive capture refers to another observation episode")
        if episode.attrs.get("profile") != "r1-public-issued-drive-v1":
            raise ValueError("episode does not contain an R1 issued-drive capture")
        trace = {}
        for group, prefix in (("initial", ""), ("commands", ""),
                              ("source/frame_measurements", ""),
                              ("source/substep_measurements", "issued_drive_")):
            for name, dataset in episode.get(group, {}).items():
                key = prefix + name
                if group == "commands" and name in {"joint_names", "drive_modes"}:
                    key = "issued_" + name if name == "drive_modes" else "issued_drive_" + name
                if key in keys:
                    trace[key] = (dataset.asstr()[()] if dataset.dtype.kind in "OSU" else dataset[()])
        for key, attr in (("loaded_pair_sha256", "pair_sha256"),
                          ("issued_drive_geometry_sha256", "geometry_sha256"),
                          ("physics_timestep_s", "physics_timestep_s")):
            trace[key] = np.asarray(episode.attrs[attr])
        trace["issued_drive_schema_version"] = np.asarray(1)
        return trace, str(episode.attrs["source_trace_sha256"]), str(episode.attrs["command_sha256"])


def _pose_from_matrix(matrix):
    from sapien.core import Pose
    quat_xyzw = Rotation.from_matrix(np.asarray(matrix, dtype=float)[:3, :3]).as_quat()
    return Pose(np.asarray(matrix, dtype=float)[:3, 3], quat_xyzw[[3, 0, 1, 2]])


def _validate_capture(trace):
    required = (
        "issued_drive_schema_version", "issued_drive_joint_names", "issued_drive_modes",
        "issued_drive_targets", "issued_drive_velocity_targets", "issued_drive_stiffness",
        "issued_drive_damping", "issued_drive_force_limit", "issued_drive_source_row",
        "issued_drive_substep_in_frame", "issued_drive_time_s",
        "initial_robot_qpos", "initial_robot_qvel", "initial_robot_joint_names",
        "initial_object_pose", "initial_object_linear_velocity_m_s",
        "initial_object_angular_velocity_rad_s", "physics_timestep_s",
    )
    missing = [key for key in required if key not in trace]
    if missing:
        raise ValueError("source trace lacks issued-drive capture fields: " + ", ".join(missing))
    if int(trace["issued_drive_schema_version"]) != 1:
        raise ValueError("unsupported issued-drive trace schema")
    pair_sha = str(trace["loaded_pair_sha256"].item())
    geometry_sha = (str(trace["issued_drive_geometry_sha256"].item())
                    if "issued_drive_geometry_sha256" in trace else None)
    if len(pair_sha) != 64 or (geometry_sha is not None and len(geometry_sha) != 64):
        raise ValueError("invalid pair or geometry SHA-256")
    names = trace["issued_drive_joint_names"].astype(str)
    n, joints = trace["issued_drive_targets"].shape
    if names.shape != (joints,) or len(set(names.tolist())) != joints:
        raise ValueError("drive joint names do not match command columns")
    for key in ("issued_drive_velocity_targets", "issued_drive_stiffness",
                "issued_drive_damping", "issued_drive_force_limit"):
        if trace[key].shape != (n, joints):
            raise ValueError(f"{key} shape differs from drive targets")
    for key in ("issued_drive_source_row", "issued_drive_substep_in_frame", "issued_drive_time_s"):
        if trace[key].shape != (n,):
            raise ValueError(f"{key} does not match substep count")
    if trace["initial_robot_qpos"].shape != (joints,) or trace["initial_robot_qvel"].shape != (joints,):
        raise ValueError("initial robot state does not match drive joints")
    if trace["initial_robot_joint_names"].astype(str).tolist() != names.tolist():
        raise ValueError("initial state joint order differs from drive order")
    if not np.isfinite(trace["issued_drive_targets"]).all() or not np.isfinite(trace["issued_drive_velocity_targets"]).all():
        raise ValueError("issued drive targets contain non-finite values")
    dt = float(trace["physics_timestep_s"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("invalid physics timestep")
    if not np.allclose(trace["issued_drive_time_s"], np.arange(n) * dt, atol=1e-12, rtol=0):
        raise ValueError("issued drive timestamps are not a continuous fixed-step clock")
    if "physics_substeps" in trace:
        steps = np.asarray(trace["physics_substeps"], dtype=int)
        counts = np.bincount(trace["issued_drive_source_row"].astype(int), minlength=len(steps))
        if len(counts) != len(steps) or not np.array_equal(counts, steps):
            raise ValueError("source-row drive counts differ from the public physics clock")
        for row, count in enumerate(steps):
            actual = trace["issued_drive_substep_in_frame"][trace["issued_drive_source_row"] == row]
            if not np.array_equal(actual, np.arange(int(count))):
                raise ValueError(f"source row {row} has a discontinuous substep index")
    return pair_sha, geometry_sha


def replay(package, source_trace, output_dir, *, audit_support_vectors=False, branch=None):
    package, source_trace, output_dir = map(Path, (package, source_trace, output_dir))
    if output_dir.exists():
        raise FileExistsError(output_dir)
    capture_keys = {
        "loaded_pair_sha256", "physics_substeps", "support_names", "issued_drive_support_names",
        "issued_drive_finger_names", "issued_drive_schema_version", "issued_drive_joint_names",
        "issued_drive_modes", "issued_drive_targets", "issued_drive_velocity_targets",
        "issued_drive_stiffness", "issued_drive_damping", "issued_drive_force_limit",
        "issued_drive_source_row", "issued_drive_substep_in_frame", "issued_drive_time_s",
        "issued_drive_geometry_sha256", "initial_robot_qpos", "initial_robot_qvel",
        "initial_robot_joint_names", "initial_object_pose",
        "initial_object_linear_velocity_m_s", "initial_object_angular_velocity_rad_s",
        "physics_timestep_s",
    }
    input_sha = _sha(source_trace)
    hdf5_input = source_trace.suffix.lower() in {".h5", ".hdf5"}
    if hdf5_input:
        trace, source_digest, expected_command_sha = _load_hdf5_capture(source_trace, capture_keys)
    else:
        with np.load(source_trace, allow_pickle=False) as z:
            trace = {key: z[key].copy() for key in z.files if key in capture_keys}
        source_digest, expected_command_sha = input_sha, None
    for key in ("issued_drive_targets", "issued_drive_velocity_targets"):
        value = trace[key]
        if value.ndim == 3 and value.shape[-1] == 1:
            trace[key] = value[..., 0]
    pair_sha, captured_geometry_sha = _validate_capture(trace)
    command_sha = _hash_arrays(trace["issued_drive_targets"], trace["issued_drive_velocity_targets"],
                               trace["issued_drive_stiffness"], trace["issued_drive_damping"],
                               trace["issued_drive_force_limit"], trace["issued_drive_source_row"],
                               trace["issued_drive_substep_in_frame"], trace["issued_drive_time_s"])
    if expected_command_sha is not None and command_sha != expected_command_sha:
        raise ValueError("HDF5 issued-drive commands differ from the captured command digest")
    pair_path = package / "paired_targets.npz"
    geom_path = package / "geometry.json"
    geometry_sha = _sha(geom_path)
    if _sha(pair_path) != pair_sha or (captured_geometry_sha is not None
                                       and geometry_sha != captured_geometry_sha):
        raise ValueError("public package pair or geometry differs from the captured run")
    targets = np.load(pair_path, allow_pickle=False)
    geometry = json.loads(geom_path.read_text())
    object_ids = np.asarray(targets["object_ids"]).astype(str)
    object_id = str(object_ids[0])
    if not np.all(object_ids == object_id) or object_id not in geometry["objects"]:
        raise ValueError("replay requires one registered object throughout the capture")
    reference = np.asarray(targets["T_world_object"], dtype=float)
    supports = r1.resolved_supports(package, geometry["supports"])
    support_names = np.asarray(trace.get(
        "issued_drive_support_names", trace.get("support_names", list(supports)))).astype(str)
    output_dir.mkdir(parents=True)
    scene, robot = r1._build_scene(planar_base=True)
    dt = float(scene.get_timestep())
    if not np.isclose(dt, float(trace["physics_timestep_s"]), atol=1e-12, rtol=0):
        raise ValueError("replay scene timestep differs from captured timestep")
    material = scene.create_physical_material(1., .9, 0.)
    r1.add_supports(scene, supports, material, float(geometry.get("support_height_m", .045)))
    body = r1.add_object(scene, package, object_id, geometry["objects"][object_id], reference[0], material)
    body.set_pose(_pose_from_matrix(trace["initial_object_pose"]))
    object_dynamic = next(c for c in body.get_components() if hasattr(c, "get_linear_velocity"))
    if not hasattr(object_dynamic, "set_linear_velocity") or not hasattr(object_dynamic, "set_angular_velocity"):
        raise RuntimeError("R1 dynamic object lacks velocity setters needed for exact initial-state replay")
    object_dynamic.set_linear_velocity(trace["initial_object_linear_velocity_m_s"])
    object_dynamic.set_angular_velocity(trace["initial_object_angular_velocity_rad_s"])
    joints = robot.get_active_joints()
    names = np.asarray([joint.get_name() for joint in joints], dtype=str)
    if not np.array_equal(names, trace["issued_drive_joint_names"].astype(str)):
        raise ValueError("R1 active-joint order differs from capture")
    modes = np.asarray([str(joint.get_drive_mode()) for joint in joints], dtype=str)
    if not np.array_equal(modes, trace["issued_drive_modes"].astype(str)):
        raise ValueError("R1 joint drive modes differ from capture")
    robot.set_root_pose(r1.sapien.Pose())
    robot.set_qpos(trace["initial_robot_qpos"])
    robot.set_qvel(trace["initial_robot_qvel"])
    for joint, value in zip(joints, trace["initial_robot_qpos"]):
        joint.set_drive_target(float(value))
        joint.set_drive_velocity_target(0.)
    nsteps = len(trace["issued_drive_targets"])
    qpos, qvel = [], []
    object_pose, object_linear, object_angular = [], [], []
    support_impulse = []
    signed_support_z = []
    finger_names = trace.get("issued_drive_finger_names", np.array(
        ["right_gripper_finger_link1", "right_gripper_finger_link2"])).astype(str)
    finger_impulse = []
    body_names = ("right_gripper_link", "left_gripper_link")
    body_impulse = []
    support_collision, self_collision, bilateral_contact = [], [], []
    robot_links = {link.entity.get_name() for link in robot.get_links()}
    prev_props = None
    if branch is not None and not 0 < branch[0] <= nsteps:
        raise ValueError("branch step must be within the recorded controls")
    for step in range(nsteps):
        stiffness = trace["issued_drive_stiffness"][step]
        damping = trace["issued_drive_damping"][step]
        force = trace["issued_drive_force_limit"][step]
        for j, joint in enumerate(joints):
            props = (stiffness[j], damping[j], force[j])
            changed = (prev_props is None or not np.array_equal(
                np.asarray(props), np.asarray(prev_props[j]), equal_nan=True))
            if changed:
                kwargs = {"stiffness": float(stiffness[j]), "damping": float(damping[j])}
                if np.isfinite(force[j]):
                    kwargs["force_limit"] = float(force[j])
                joint.set_drive_property(**kwargs)
            joint.set_drive_target(float(trace["issued_drive_targets"][step, j]))
            joint.set_drive_velocity_target(float(trace["issued_drive_velocity_targets"][step, j]))
        prev_props = list(zip(stiffness.copy(), damping.copy(), force.copy()))
        r1.rg.step_sim(scene, robot)
        if branch is not None and step + 1 == branch[0]:
            return branch[1](scene, robot, body, object_dynamic, supports, geometry, trace, output_dir)
        support_load = {name: 0. for name in support_names}
        support_z = dict.fromkeys(support_names, 0.) if audit_support_vectors else None
        finger_load = {name: 0. for name in finger_names}
        body_load = dict.fromkeys(body_names, 0.)
        support_hit = False
        self_hit = False
        for contact in scene.get_contacts():
            a, b = (bodypart.get_entity().get_name() for bodypart in contact.bodies)
            impulse = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
            if impulse <= 1e-6:
                continue
            if object_id not in (a, b):
                support_hit |= ((a in robot_links and b in supports) or (b in robot_links and a in supports))
                self_hit |= (a in robot_links and b in robot_links and a != b)
                continue
            other = b if a == object_id else a
            if other in support_load:
                if support_z is not None:
                    support_z[other] += (1 if a == object_id else -1) * sum(
                        float(point.impulse[2]) for point in contact.points)
                support_load[other] += sum(abs(float(point.impulse[2])) for point in contact.points
                                           if abs(float(point.normal[2])) > .8
                                           and abs(float(point.impulse[2])) > 1e-6)
            if other in finger_load:
                finger_load[other] += impulse
            elif other in body_load:
                body_load[other] += impulse
        qpos.append(robot.get_qpos().copy())
        qvel.append(robot.get_qvel().copy())
        object_pose.append(body.get_pose().to_transformation_matrix().copy())
        object_linear.append(np.asarray(object_dynamic.get_linear_velocity()).copy())
        object_angular.append(np.asarray(object_dynamic.get_angular_velocity()).copy())
        support_impulse.append([support_load[name] for name in support_names])
        if support_z is not None:
            signed_support_z.append(list(support_z.values()))
        finger_impulse.append([finger_load[name] for name in finger_names])
        body_impulse.append(list(body_load.values()))
        support_collision.append(support_hit)
        self_collision.append(self_hit)
        bilateral_contact.append(all(finger_load[name] > 1e-6 for name in finger_names))
    if len(qpos) != nsteps:
        raise RuntimeError(f"replay captured {len(qpos)}/{nsteps} substeps")
    output = output_dir / "issued_drive_replay.npz"
    support_audit = ({"support_signed_world_z_ns": np.asarray(signed_support_z)}
                     if audit_support_vectors else {})
    np.savez_compressed(
        output, replay_schema_version=np.asarray(1, dtype=np.int16),
        source_trace_sha256=np.asarray(source_digest),
        command_sha256=np.asarray(command_sha), loaded_pair_sha256=np.asarray(pair_sha),
        geometry_sha256=np.asarray(geometry_sha), source_row=trace["issued_drive_source_row"],
        substep_in_frame=trace["issued_drive_substep_in_frame"], time_s=trace["issued_drive_time_s"],
        joint_names=names, support_names=support_names, finger_names=finger_names,
        qpos=np.asarray(qpos), qvel=np.asarray(qvel), object_pose=np.asarray(object_pose),
        object_linear_velocity_m_s=np.asarray(object_linear),
        object_angular_velocity_rad_s=np.asarray(object_angular),
        support_impulse_ns=np.asarray(support_impulse), finger_impulse_ns=np.asarray(finger_impulse),
        gripper_body_names=np.asarray(body_names), gripper_body_impulse_ns=np.asarray(body_impulse),
        support_collision=np.asarray(support_collision, dtype=bool),
        self_collision=np.asarray(self_collision, dtype=bool),
        bilateral_contact=np.asarray(bilateral_contact, dtype=bool),
        initial_robot_qpos=trace["initial_robot_qpos"], initial_robot_qvel=trace["initial_robot_qvel"],
        initial_object_pose=trace["initial_object_pose"],
        initial_object_linear_velocity_m_s=trace["initial_object_linear_velocity_m_s"],
        initial_object_angular_velocity_rad_s=trace["initial_object_angular_velocity_rad_s"],
        physics_timestep_s=np.asarray(dt, dtype=float), **support_audit)
    receipt = {
        "profile": "r1-public-issued-drive-replay-v1",
        "replay_input": str(source_trace),
        "replay_input_format": "hdf5" if hdf5_input else "npz",
        "replay_input_sha256": input_sha,
        "source_trace_sha256": source_digest,
        "pair_sha256": pair_sha,
        "geometry_sha256": geometry_sha,
        "command_sha256": command_sha,
        "substeps": nsteps,
        "physics_timestep_s": dt,
        "replay_trace": str(output),
        "replay_trace_sha256": _sha(output),
        "independent_scene_replay": True,
        "route_or_release_logic_reused": False,
    }
    if not hdf5_input:
        receipt["source_trace"] = str(source_trace)
    (output_dir / "replay_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("source_trace", type=Path, help="Captured trace NPZ or issued-drive episode HDF5")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--audit-support-vectors", action="store_true",
                        help="Also save all signed vertical contact impulses on the object")
    args = parser.parse_args()
    print(json.dumps(replay(args.package, args.source_trace, args.output_dir,
                            audit_support_vectors=args.audit_support_vectors), indent=2))


if __name__ == "__main__":
    main()
