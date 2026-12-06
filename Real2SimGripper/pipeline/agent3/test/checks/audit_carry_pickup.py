"""Measure grasp drift during the physical pickup and carry to a named station."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
import trimesh

from pipeline.agent3.test.checks.plan_release_station import PAD_FORWARD, world_from_base
from pipeline.shared.robot_config import urdf_path


def measured_pad_fk(qpos, names):
    base = [names.index(f"planar_joint_{axis}") for axis in ("x", "y", "yaw")]
    model = pin.buildModelFromUrdf(str(urdf_path("r1")))
    data = model.createData()
    columns = [names.index(name) for name in list(model.names)[1:]]
    frame = model.getFrameId("right_gripper_link")
    pads = []
    for q in qpos:
        pin.framesForwardKinematics(model, data, q[columns].astype(float))
        pad = world_from_base(q[base]) @ data.oMf[frame].homogeneous
        pad[:3, 3] += PAD_FORWARD * pad[:3, 0]
        pads.append(pad)
    return np.asarray(pads)

def audit(package, physics, config, support, output):
    trace_path = physics / "multicontact_trace.npz"
    verdict = json.loads((physics / "verdict.json").read_text())
    gates = json.loads(config.read_text())
    geometry = json.loads((package / "geometry.json").read_text())
    pair_hash = hashlib.sha256((package / "paired_targets.npz").read_bytes()).hexdigest()
    with np.load(trace_path, allow_pickle=False) as trace:
        if pair_hash != str(trace["loaded_pair_sha256"]):
            raise ValueError("Trace uses another pair")
        transitions = [t for t in verdict["release_station_plan_transitions"]
                       if t["support_id"] == support and "lowering_control_row" in t]
        transition, = transitions
        start = transition["start_control_row"]
        arrival = transition["lowering_control_row"] - 1
        row_ids = trace["issued_drive_source_row"]
        stop, = np.flatnonzero((row_ids == arrival) & (
            trace["issued_drive_substep_in_frame"] == trace["physics_substeps"][arrival] - 1))
        release_events = trace["release_event_indices"]
        previous = int(release_events[release_events < start].max(initial=-1))
        lift = np.flatnonzero(trace["initial_lift_command_rows"][previous+1:start]) + previous + 1
        if not len(lift):
            raise ValueError("No initial physical trial before target carry")
        begin = int(np.searchsorted(row_ids, lift[0]))
        take = slice(begin, stop + 1)
        rows = row_ids[take]
        qpos = trace["issued_drive_measured_qpos"][take]
        poses = trace["issued_drive_measured_object_pose"][take]
        names = list(trace["issued_drive_joint_names"])
        pads = measured_pad_fk(qpos, names)
        final = np.r_[rows[:-1] != rows[1:], True]
        np.testing.assert_allclose(np.asarray(pads)[final], trace["actual_pad"][rows[final]], atol=1e-5, rtol=0)
        object_to_pad = np.linalg.solve(poses, pads)
        anchor = trace["live_carry_object_to_pad"][start]
        np.testing.assert_allclose(anchor,
            np.linalg.solve(trace["actual_object"][start-1], trace["actual_pad"][start-1]), atol=1e-9, rtol=0)
        delta = np.linalg.solve(anchor, object_to_pad)
        distance = np.linalg.norm(delta[:, :3, 3], axis=1) * 1000
        angle = np.degrees(Rotation.from_matrix(delta[:, :3, :3]).magnitude())
        span = gates.get("verification", {}).get("rest_position_span_mm", 5.)
        obj = geometry["objects"][verdict["object_id"]]
        vertices = trimesh.load_mesh(package / obj.get("collision_mesh", obj["mesh"]), process=False).vertices
        angle_budget = float(np.degrees(np.arctan2(span / 1000, np.ptp(vertices[:, 2]))))
        first_motion = np.flatnonzero(trace["transport_confirmed_rows"][start:arrival+1])
        if not len(first_motion):
            raise ValueError("No physically gated transport progress")
        motion_row = int(first_motion[0] + start)
        origin = str(trace["origin_support_ids"][start])
        origin_column = list(trace["issued_drive_support_names"]).index(origin)
        record = [
            dict(source_frame=int(trace["source_frames"][row]), control_row=int(row),
                 substep=int(trace["issued_drive_substep_in_frame"][begin+j]),
                 time_s=float(trace["issued_drive_time_s"][begin+j]),
                 grasp_slip_mm=float(distance[j]), grasp_slip_deg=float(angle[j]),
                 origin_support_ns=float(trace["issued_drive_support_impulse_ns"][begin+j, origin_column]),
                 bilateral=bool(trace["issued_drive_bilateral_contact"][begin+j]),
                 base_transport=bool(trace["transport_confirmed_rows"][row]))
            for j, row in enumerate(rows)
        ]
        def first(mask):
            found = np.flatnonzero(mask)
            return record[found[0]] if len(found) else None

        summary = dict(pair_sha256=pair_hash, trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),
                       support=support, anchor_source_frame=int(trace["source_frames"][start-1]),
                       arrival=record[-1], first_control_row_after_anchor=record[np.flatnonzero((rows == start) & final)[0]],
                       first_base_transport=first(rows >= motion_row), translation_band_mm=span,
                       rotation_band_deg=angle_budget,
                       first_translation_crossing=first((rows >= start) & (distance > span)),
                       first_rotation_crossing=first((rows >= start) & (angle > angle_budget)),
                       first_loss_of_bilateral_after_anchor=first((rows >= start) & ~trace["issued_drive_bilateral_contact"][take]))
    output.mkdir()
    with (output / "carry-substeps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, record[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(record)
    (output / "carry-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "physics", "config"):
        parser.add_argument(name, type=Path)
    parser.add_argument("support")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.package, args.physics, args.config, args.support, args.output)
