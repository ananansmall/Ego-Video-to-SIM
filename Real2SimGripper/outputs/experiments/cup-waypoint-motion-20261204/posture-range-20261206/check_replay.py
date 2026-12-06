"""Check unchanged motion gates, dense torso readback, and direct HDF5 replay."""
import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("--dense-mechanical", action="store_true")
args = parser.parse_args()
run = args.run
physics = run / "physics"
verdict = json.loads((physics / "verdict.json").read_text())
gates = verdict["hard_gates"]
with np.load(physics / "multicontact_trace.npz") as trace:
    idx = trace["arm_joint_indices"][6:9]
    signs = [1, 1, -1]
    dense = np.rad2deg(np.cumsum(trace["issued_drive_measured_qpos"][:, idx] * signs, axis=1))
    command = np.rad2deg(np.cumsum(trace["arm_joint_targets"][:, 6:9] * signs, axis=1))
    mechanical = {}
    if args.dense_mechanical:
        root = Path(__file__).resolve().parents[4]
        urdf = root / "third_party/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf"
        names = trace["issued_drive_joint_names"].tolist()
        limits = [(names.index(joint.attrib["name"]), float(joint.find("limit").attrib["lower"]),
                   float(joint.find("limit").attrib["upper"]))
                  for joint in ET.parse(urdf).getroot().findall("joint")
                  if joint.attrib.get("type") == "revolute" and joint.attrib["name"] in names]
        columns, low, high = np.asarray(limits).T
        measured = trace["issued_drive_measured_qpos"][:, columns.astype(int)]
        margins = np.minimum(measured - low, high - measured)
        step, axis = np.unravel_index(margins.argmin(), margins.shape)
        mechanical = {"dense_joint_min_margin_deg": float(np.rad2deg(margins[step, axis])),
                      "dense_joint_min_margin_joint": names[int(columns[axis])],
                      "dense_joint_min_margin_control_row": int(trace["issued_drive_source_row"][step])}
        assert margins[step, axis] >= 0., mechanical
fields = ("source_row", "substep_in_frame", "time_s", "qpos", "qvel", "object_pose",
          "object_linear_velocity_m_s", "object_angular_velocity_rad_s",
          "support_impulse_ns", "finger_impulse_ns", "gripper_body_impulse_ns",
          "support_collision", "self_collision", "bilateral_contact")
a5a6 = run / "a5a6"
with np.load(a5a6 / "replay/issued_drive_replay.npz") as original, np.load(
        a5a6 / "direct-hdf/issued_drive_replay.npz") as hdf:
    for key in (*fields, "command_sha256", "loaded_pair_sha256", "geometry_sha256"):
        np.testing.assert_array_equal(original[key], hdf[key], err_msg=key)
limit = np.array(gates["torso_pitch_limit_deg"])
np.testing.assert_array_equal(limit, [12., 16., 18.])
peak = np.abs(dense).max(axis=0)
command_peak = np.abs(command).max(axis=0)
assert np.all(peak <= limit), peak
assert np.all(command_peak <= limit), command_peak
assert [verdict["physics_gate_lift_clearance_mm"], verdict["physics_gate_lift_hold_mm"]] == [50., 40.]
assert gates["joint_limits_ok"] and gates["lift_confirmed"] and not gates["premature_transport_rows"]
assert not (gates["robot_support_collision_frames"] or gates["self_collision_gate_frames"])
auth, = verdict["release_authorization_source_frames"]
opening, = verdict["release_event_source_frames"]
withdrawal, = verdict["withdrawal_clear_source_frames"]
rest, = verdict["released_rest_records"]
assert auth < opening <= withdrawal and rest["rested"] and rest["settle_source_seconds"] >= 1.
assert rest["support_only_all"] and rest["no_robot_collision"] and rest["no_regrasp"]
with (physics / "head_object_pixels.csv").open() as f:
    visibility = list(csv.DictReader(f))
assert {row["saved_pose_convention"] for row in visibility} == {"optical_mount"}
open_row, = (row for row in visibility if int(row["execution_frame"]) == opening)
report = {
    **mechanical,
    "dense_torso_max_deg": peak.tolist(), "command_torso_max_deg": command_peak.tolist(),
    "torso_limit_deg": limit.tolist(), "substeps": len(dense), "exact_hdf5_replay_arrays": list(fields),
    "head_frames_with_cup": sum(int(row["visible_object_pixels"]) > 0 for row in visibility),
    "head_frames": len(visibility), "head_at_opening": open_row,
}
(a5a6 / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
