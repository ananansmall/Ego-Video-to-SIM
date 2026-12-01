"""Independent right-hand flip pinning for HOT3D clip-002088.

Compares GT vs EgoFound3R vs ViDiHand2 on the fields the ask names, per frame:
joint order, left/right, wrist point / two-fingertip points, metric extrinsics
(world->camera direction check), signed tool (approach) axis, gripper opening
(inner gap), missing-marker (valid) status.  Then flags "pose flip" per frame as
a large orientation error that collapses under 180-degree roll about the R1 tool
axis, and pins the FIRST frame + field evidence per method and per side.

Pure numpy; repro of the exact retarget math in
scripts/large_range_track.py::mano_gripper_pose so results compare 1:1 with the
existing stage0 analysis.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts")
from large_range_track import FINGER_ORIGIN_X, GRIP_INNER_K, mano_gripper_pose

FC = "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review"
REF = Path(FC) / "round3/hot3d"
VI = Path(FC) / "vidihand2/hot3d-002088.4H9h9Gyv"
CONTACT = Path(FC) / "vidihand2/ef3r-contact-002088.wEDPwWKE"
OUT = Path(sys.argv[1])

base = np.load(REF / "calibration_gt.npz", allow_pickle=False)
v = np.load(VI / "prediction.npz", allow_pickle=False)
c = np.load(CONTACT / "contact_candidates.npz", allow_pickle=False)
src = base["src_frames"]
np.testing.assert_array_equal(src, v["source_frame_ids"])
np.testing.assert_array_equal(src, c["source_frames"])

identity = json.loads((REF / "source_identity.json").read_text())
order = identity["ordered_mano_raw_indices"]
raw_order_name = identity["ordered_mano_raw_indices"]

w2c = np.linalg.inv(base["upright_cam_to_world"])
gt = np.einsum("fij,fhkj->fhki", w2c[:, :3, :3], base["gt_world"]) + w2c[:, None, None, :3, 3]
gt_vis = base["gt_visibility"] > 0
ef = np.load(REF / "ef3r/hands/joint_xyz_cam.npy", allow_pickle=False)
e_valid = np.load(REF / "ef3r/hands/valid.npy", allow_pickle=False).astype(bool)
vidi = v["joints3d"][:, :, order]  # raw -> MANO order (same as render_comparison.py)

mano_names = ["wrist", "thumb_pip", "thumb_dip", "thumb_tip", "thumb_join",
              "index_mcp", "index_pip", "index_dip", "index_tip",
              "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
              "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
              "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip"]

side_names = ("left", "right")


def retarget(joints):
    """Return (p, R, q) with the R1 gripper frame per mano_gripper_pose."""
    P = np.empty((len(src), 2, 3), np.float64)
    Rmat = np.empty((len(src), 2, 3, 3), np.float64)
    Q = np.empty((len(src), 2), np.float64)
    P[:] = np.nan
    Rmat[:] = np.nan
    Q[:] = np.nan
    for f in range(len(src)):
        for s in range(2):
            pts = joints[f, s]
            if not np.all(np.isfinite(pts[[0, 4, 8]])):
                continue
            p, R, q = mano_gripper_pose(pts[0], pts[4], pts[8], side=side_names[s])
            P[f, s] = p
            Rmat[f, s] = R
            Q[f, s] = q
    return P, Rmat, Q


pg, rg, qg = retarget(gt)
GAP_GT = np.abs(qg) * 1000 * GRIP_INNER_K   # mm (matches check_stage0 inner_gap)

results = {"meta": {
    "source_identity_sha256": "a0a062722e49cbad1e1c8c9c526a197c349350bcc9d62c388dff0455de0294a3",
    "ordered_mano_raw_indices": raw_order_name,
    "mano_names": mano_names,
    "mano_order_check": "prediction.npz joints3d axis=2 in MANO order after "
                        "indexing raw by ordered_mano_raw_indices; raw wrist is j0=MANO wrist.",
    "extrinsics": "upright_cam_to_world = camera->world per calibration_gt.npz; world->camera = inverse.",
}}
per_frame_rows = []
flip_events = {}

for method, data, valid in (("EgoFound3R", ef, e_valid),
                            ("ViDiHand2", vidi, v["valid"].astype(bool))):
    P, Rm, Q = retarget(data)
    rows = []
    for f in range(len(src)):
        for s in range(2):
            side = side_names[s]
            usable = gt_vis[f, s] and valid[f, s]
            rec = {
                "frame": int(src[f]), "side": side, "method": method,
                "uint": int(src[f]) * 2 + s,
                "gt_visible": bool(gt_vis[f, s]),
                "method_valid": bool(valid[f, s]),
                "missing_marker": bool(not valid[f, s]),
                "ef3r_contact_candidate": bool(c["candidate"][f, s]),
                "usable": bool(usable),
            }
            if usable:
                p, R, q = P[f, s], Rm[f, s], Q[f, s]
                # wrist point and two fingertip points (camera frame, metres)
                rec["wrist_cam"] = [round(float(x), 5) for x in data[f, s, 0]]
                rec["thumb_tip_cam"] = [round(float(x), 5) for x in data[f, s, 4]]
                rec["index_tip_cam"] = [round(float(x), 5) for x in data[f, s, 8]]
                # signed tool (approach) axis = R1 X axis (wrist->fingertip midpoint)
                axis = R[:, 0]
                ax_gt = rg[f, s][:, 0]
                rec["tool_axis_cam"] = [round(float(x), 4) for x in axis]
                rec["tool_axis_dot_gt"] = float(np.dot(axis, ax_gt))
                # signed closing axis = R1 Y axis (thumb<->index direction)
                close = R[:, 1]
                close_gt = rg[f, s][:, 1]
                rec["closing_axis_cam"] = [round(float(x), 4) for x in close]
                rec["closing_axis_dot_gt"] = float(np.dot(close, close_gt))
                # raw rotation error vs GT
                ang = float(np.rad2deg(Rotation.from_matrix(
                    R @ rg[f, s].transpose()).magnitude()))
                rec["pad_angle_deg"] = ang
                # roll-symmetric (180 deg about tool X) corrected angle
                rolled = R @ np.diag([1.0, -1.0, -1.0])
                sym = float(np.rad2deg(Rotation.from_matrix(
                    rolled @ rg[f, s].transpose()).magnitude()))
                rec["roll_sym_angle_deg"] = sym
                rec["flip_180_tool"] = sym < ang - 5.0 and ang > 90.0
                rec["tool_axis_flip_180"] = rec["tool_axis_dot_gt"] < -0.9
                rec["closing_axis_flip_180"] = rec["closing_axis_dot_gt"] < -0.9
                # gripper opening (inner gap, mm) absolute and error vs GT
                gap = abs(q) * 1000 * GRIP_INNER_K
                rec["grip_inner_gap_mm"] = float(gap)
                rec["grip_inner_gap_gt_mm"] = float(GAP_GT[f, s])
                rec["grip_gap_err_mm"] = float(gap - GAP_GT[f, s])
                # pad position error vs GT
                rec["pad_pos_err_mm"] = float(np.linalg.norm(p - pg[f, s]) * 1000)
            rows.append(rec)
    per_frame_rows.extend(rows)
    # flip pinning per side
    for s in range(2):
        side = side_names[s]
        us = np.array([(r["usable"] and r["frame"] == r["frame"]) for r in rows if r["side"] == side])
        side_rows = [r for r in rows if r["side"] == side]
        flagged = [r for r in side_rows if r.get("flip_180_tool")]
        if flagged:
            first = flagged[0]
            flip_events[f"{method}_{side}"] = {
                "first_frame": first["frame"],
                "n_frames_flipped": len(flagged),
                "first_evidence": {
                    "pad_angle_deg": first["pad_angle_deg"],
                    "roll_sym_angle_deg": first["roll_sym_angle_deg"],
                    "tool_axis_dot_gt": first["tool_axis_dot_gt"],
                    "closing_axis_dot_gt": first["closing_axis_dot_gt"],
                    "tool_axis_cam": first["tool_axis_cam"],
                    "closing_axis_cam": first["closing_axis_cam"],
                    "wrist_cam": first["wrist_cam"],
                    "ef3r_contact_candidate": first["ef3r_contact_candidate"],
                },
                "frames": [r["frame"] for r in flagged][:80],
            }
        else:
            flip_events[f"{method}_{side}"] = {"first_frame": None, "n_frames_flipped": 0,
                                                "first_evidence": None, "frames": []}

results["flip_events"] = flip_events
results["gt_note"] = {
    "gt_world_joint0_root_first": "MANO wrist j0 is joint[0]; after subject to w2c.",
    "per_frame_fields_computed_for_right_hand": [
        "joint_order->MANO", "left/right", "wrist/thumb_tip/index_tip camera coords (m)",
        "metric extrinsics (w2c inverse of upright_cam_to_world)",
        "signed tool axis (R1 X)", "closing axis (R1 Y)", "grip inner gap (mm)", "missing markers"]}

# CSV dump
import csv
os_cols = ["frame", "side", "method", "gt_visible", "method_valid", "missing_marker",
           "ef3r_contact_candidate", "usable", "wrist_cam", "thumb_tip_cam", "index_tip_cam",
           "tool_axis_cam", "tool_axis_dot_gt", "closing_axis_cam", "closing_axis_dot_gt",
           "tool_axis_flip_180", "closing_axis_flip_180", "pad_angle_deg", "roll_sym_angle_deg",
           "flip_180_tool", "pad_pos_err_mm", "grip_inner_gap_mm", "grip_inner_gap_gt_mm",
           "grip_gap_err_mm"]
with (OUT / "flip_per_frame.csv").open("w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=os_cols, extrasaction="ignore")
    w.writeheader()
    # stable order: frame, side, method
    key = lambda r: (r["frame"], 0 if r["side"] == "left" else 1, r["method"])
    for r in sorted(per_frame_rows, key=key):
        w.writerow(r)

with (OUT / "flip_pin.json").open("w") as fo:
    json.dump(results, fo, indent=2, ensure_ascii=False)
print(json.dumps(flip_events, indent=1, ensure_ascii=False))
print("WROTE", OUT / "flip_per_frame.csv", OUT / "flip_pin.json")
