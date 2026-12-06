"""Read back nominal, issued and measured wrist/head FK from a coordinated physical run."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
import json
from check_release_view_ik import URDF


def audit(run, names_path, output):
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    names = json.loads(names_path.read_text())
    order = [names.index(n) for n in list(model.names)[1:]]
    links = [model.getFrameId(name) for name in ("left_gripper_link","right_gripper_link","zed_link")]

    def pose(q, base):
        pin.framesForwardKinematics(model, data, q[order])
        world = pin.SE3(Rotation.from_euler("z",base[2]).as_matrix(), np.r_[base[:2],0.])
        return [world * data.oMf[i] for i in links]

    def angle(head, obj):
        d = head.actInv(obj)
        return float(np.degrees(np.arctan2(np.linalg.norm(d[:2]),d[2])))

    with np.load(run/"physics/multicontact_trace.npz", allow_pickle=False) as t:
        fields = {k:t[k] for k in ("source_frames","coordination_level","coordination_commands_rad",
                  "coordination_joint_indices","arm_joint_indices","nominal_arm_targets","q_actual",
                  "actual_object","base_world_se2","base_world_se2_target")}
    keys = fields["coordination_joint_indices"]
    commanded = fields["coordination_commands_rad"]
    rows = []
    with (run/"head_visibility.csv").open() as fp:
        visibility = list(csv.DictReader(fp))
    if len(visibility) != len(commanded):
        raise ValueError("camera and command length mismatch")
    for i, frame in enumerate(fields["source_frames"]):
        if int(visibility[i]["execution_frame"]) != frame:
            raise ValueError("camera and command frame mismatch")
        actual = fields["q_actual"][i]
        candidate = actual.copy()
        candidate[keys] = commanded[i]
        nominal = actual.copy()
        nominal[keys] = commanded[0]
        nominal[fields["arm_joint_indices"]] = fields["nominal_arm_targets"][i]
        base = fields["base_world_se2_target"][i]
        ref, cmd, measured = pose(nominal,base),pose(candidate,base),pose(actual,fields["base_world_se2"][i])
        obj = fields["actual_object"][i,:3,3]
        prev = fields["actual_object"][max(0,i-1),:3,3]
        observed = angle(measured[2],obj)
        if abs(observed - float(visibility[i]["bottle_axis_delta_deg"])) > .01:
            raise ValueError(f"camera angle disagrees with FK at row {i}")
        row = dict(row=i,execution_frame=int(frame),level=fields["coordination_level"][i],
                   nominal_angle_deg=angle(ref[2],prev),issued_angle_deg=angle(cmd[2],prev),
                   actual_angle_deg=observed,visible_pixels=int(visibility[i]["visible_object_pixels"]))
        for idx,side in enumerate(("left","right")):
            for label,a,b in (("nominal_issued",ref,cmd),("issued_measured",cmd,measured)):
                row[f"{side}_{label}_mm"] = 1000*np.linalg.norm(a[idx].translation-b[idx].translation)
                row[f"{side}_{label}_deg"] = np.rad2deg(np.linalg.norm(pin.log3(a[idx].rotation.T@b[idx].rotation)))
        rows.append(row)
    with output.open("w", newline="") as fp:
        w=csv.DictWriter(fp,rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("run","joint_names","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    audit(args.run,args.joint_names,args.output)
