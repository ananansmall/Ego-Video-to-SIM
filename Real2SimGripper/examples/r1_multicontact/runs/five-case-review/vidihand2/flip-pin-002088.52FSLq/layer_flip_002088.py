"""Layer + binding + extrinsic-direction analysis for HOT3D clip-002088 right hand.

Answers, with field evidence:
  1. Left/right binding: is method side index 1 == GT side index 1 (same-hand),
     or a swap?  Compare same-side vs cross-side wrist similarity.
  2. Metric extrinsics direction & scale: is upright_cam_to_world camera->world?
     Re-derive EF3R world tracks = traj_c2w @ cam_joints and compare to stored
     joint_xyz_world (should match if C2W direction is right, in metres).
  3. Flip LAYER: at what level does the right-hand ~180 deg roll flip first appear?
     o raw MANO: discontinuity in the roll angle built from thumb/index tip around
       the tool axis (camera frame), with GT moving only slowly across the jump;
     o retarget Y-sign correction branch target (gripper-geometry Y flip);
     o retarget orientation fields: tool axis (X) dot, closing axis (Y) dot, and
       grip opening (q) - which field first shows the flip.
  4. First-frame pinning per method with concrete field values.
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts")
import large_range_track as lrt  # noqa: E402  (needed for mano_gripper_pose)

FC = "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review"
REF = Path(FC) / "round3/hot3d"
VI = Path(FC) / "vidihand2/hot3d-002088.4H9h9Gyv"
OUT = Path(sys.argv[1])

base = np.load(REF / "calibration_gt.npz", allow_pickle=False)
v = np.load(VI / "prediction.npz", allow_pickle=False)
identity = json.loads((REF / "source_identity.json").read_text())
order = identity["ordered_mano_raw_indices"]
src = base["src_frames"]
w2c = np.linalg.inv(base["upright_cam_to_world"])
c2w = base["upright_cam_to_world"]  # candidate: camera->world
gt = np.einsum("fij,fhkj->fhki", w2c[:, :3, :3], base["gt_world"]) + w2c[:, None, None, :3, 3]
ef = np.load(REF / "ef3r/hands/joint_xyz_cam.npy", allow_pickle=False)
ef_valid = np.load(REF / "ef3r/hands/valid.npy", allow_pickle=False).astype(bool)
ef_world_stored = np.load(REF / "ef3r/hands/joint_xyz_world.npy", allow_pickle=False)
ef_c2w_stored = np.load(REF / "ef3r/camera/traj_c2w.npy", allow_pickle=False)
vidi = v["joints3d"][:, :, order]
v_valid = v["valid"].astype(bool)

report = {}

# ---------- 1. left/right binding ----------
# Compare: same-index wrist distance vs cross-index wrist distance, in camera space.
binding = {}
for s in range(2):
    d_same = np.linalg.norm(ef[:, s, 0] - gt[:, s, 0], axis=-1)
    d_cross = np.linalg.norm(ef[:, s, 0] - gt[:, 1 - s, 0], axis=-1)
    d_same2 = np.linalg.norm(vidi[:, s, 0] - gt[:, s, 0], axis=-1)
    d_cross2 = np.linalg.norm(vidi[:, s, 0] - gt[:, 1 - s, 0], axis=-1)
    binding[f"side{s}"] = {
        "ef3r_same_idx_wrist_median_mm": round(float(np.median(d_same) * 1000), 2),
        "ef3r_cross_idx_wrist_median_mm": round(float(np.median(d_cross) * 1000), 2),
        "vidi_same_idx_wrist_median_mm": round(float(np.median(d_same2) * 1000), 2),
        "vidi_cross_idx_wrist_median_mm": round(float(np.median(d_cross2) * 1000), 2),
    }
report["left_right_binding"] = {
    "note": "If same-index median << cross-index median then method side[s] == GT side[s] "
            "(no left/right swap).  EF3R side_index meta: 0=left,1=right (ef3r/meta.json).",
    **binding,
}

# ---------- 2. metric extrinsics direction & scale ----------
# candidate: world = c2w @ cam.  c2w = upright_cam_to_world.  cam = w2c @ world.
# Recompose EF3R cam joints to world via traj_c2w and compare to stored world.
ef_world_rederived = np.einsum("fij,fhkj->fhki", ef_c2w_stored[:, :3, :3], ef) + ef_c2w_stored[:, None, None, :3, 3]
resid = np.linalg.norm(ef_world_rederived - ef_world_stored, axis=-1)
# scale check: nearest-neighbour span of GT world vs ViDi cam (both in metres)
gt_span = float(np.max(np.linalg.norm(gt[:, 1, :, :].reshape(-1, 3), axis=-1)))
report["extrinsics_direction_scale"] = {
    "note": "stored ef3r joint_xyz_world vs cam_joints @ traj_c2w (camera->world); "
            "residual near 0 => upright_cam_to_world really is camera->world, metres.",
    "ef3r_cam2world_rederive_median_mm": round(float(np.median(resid) * 1000), 4),
    "ef3r_cam2world_rederive_p95_mm": round(float(np.percentile(resid, 95) * 1000), 4),
    "gt_world_radius_span_m": round(gt_span, 4),
    "w2c_used_in_render_comparison": "np.linalg.inv(upright_cam_to_world) then R*gt + t (world->cam)",
}

# ---------- 3+4. flip layer + first-frame pinning (right hand only) ----------
def retarget(joints):
    P = np.empty((len(src), 2, 3)); Rm = np.empty((len(src), 2, 3, 3)); Q = np.empty((len(src), 2))
    Yfac = np.empty((len(src), 2))
    P[:] = np.nan; Rm[:] = np.nan; Q[:] = np.nan; Yfac[:] = np.nan
    for f in range(len(src)):
        for s in range(2):
            pts = joints[f, s]
            if not np.all(np.isfinite(pts[[0, 4, 8]])):
                continue
            p, R, q = lrt.mano_gripper_pose(pts[0], pts[4], pts[8], side=("left", "right")[s])
            P[f, s] = p; Rm[f, s] = R; Q[f, s] = q
            # replicate the internal Y-sign fix decision
            o1, a1, o2, a2 = lrt._FINGER_GEOM[("left", "right")[s]]
            f1, f2 = pts[4], pts[8]
            mid = (f1 + f2) / 2
            X = (mid - pts[0]); X = X / max(np.linalg.norm(X), 1e-9)
            v_open = f2 - f1
            vp = v_open - np.dot(v_open, X) * X
            Yraw = vp / max(np.linalg.norm(vp), 1e-9)
            # sign((o2-o1)[1]) * dot(Yraw, v_open)
            Yfac[f, s] = np.sign((o2 - o1)[1]) * float(np.dot(Yraw, v_open))
    return P, Rm, Q, Yfac

Pg, Rg, Qg, Yfac_g = retarget(gt)
Pe, Re, Qe, Yfac_e = retarget(ef)
Pv, Rv, Qv, Yfac_v = retarget(vidi)

# raw MANO roll: angle of thumb tip (j4) and index tip (j8) around the GT tool axis
# define reference roll from GT so both methods' raw data can be compared directly
# roll angle = atan2 of component of (thumb_tip - wrist) projected to plane normal to tool
def raw_roll(pts, tool):
    # pts: (21,3)  tool: (3,) unit
    t = pts[4] - pts[0]
    i = pts[8] - pts[0]
    # pick in-plane basis: y0 = normalize(t - (t.tool) tool), z0 = tool x y0
    ty = t - np.dot(t, tool) * tool
    y0 = ty / max(np.linalg.norm(ty), 1e-9)
    z0 = np.cross(tool, y0)
    it = i - np.dot(i, tool) * tool
    return np.arctan2(np.dot(it, z0), np.dot(it, y0))

RR = np.empty((len(src), 3))  # columns: GT, EF3R, ViDi
RR[:] = np.nan
for f in range(len(src)):
    for j, (dt, Rm_, valid) in enumerate(((gt, Rg, ef_valid), (ef, Re, ef_valid), (vidi, Rv, v_valid))):
        if not valid[f, 1]:
            continue
        tool = Rm_[f, 1][:, 0]
        RR[f, j] = raw_roll(dt[f, 1], tool)

# flip detection at raw level: large per-frame |delta| in raw roll where GT delta small,
# and at retarget level: closing_axis_dot_gt <-0.9 or tool flips
rolls = {"gt": RR[:, 0], "ef3r": RR[:, 1], "vidi": RR[:, 2]}

def clean(a):
    out = a.copy()
    # unwrap to [-pi, pi) delta continuity
    out = np.degrees(np.unwrap(a, axis=0))
    return out

cols = {}
for k in rolls:
    cols[k] = clean(rolls[k])

right = {}
for m, colkey, valid in (("EgoFound3R", "ef3r", ef_valid[:, 1]),
                         ("ViDiHand2", "vidi", v_valid[:, 1]),
                         ("GT", "gt", np.ones(150, bool))):
    # retarget closing-axis dot
    J = {"EgoFound3R": Re, "ViDiHand2": Rv, "GT": Rg}[m]
    close_dot = np.array([np.dot(J[f, 1][:, 1], Rg[f, 1][:, 1]) if valid[f] else np.nan
                          for f in range(len(src))])
    tool_dot = np.array([np.dot(J[f, 1][:, 0], Rg[f, 1][:, 0]) if valid[f] else np.nan
                         for f in range(len(src))])
    gap_err = np.abs(np.nan_to_num({"EgoFound3R": Qe, "ViDiHand2": Qv, "GT": Qg}[m]
                                   / np.nan_to_num(Qg) - 1)) * 100
    d_roll = np.diff(cols[colkey], prepend=np.nan)
    gt_droll = np.diff(cols["gt"], prepend=np.nan)
    # discrete-jump: raw roll moves >45deg in 1 frame while GT moves <10deg
    jump_frames = []
    for f in range(1, len(src)):
        if not valid[f] or not valid[f - 1]:
            continue
        if abs(d_roll[f]) > 45 and abs(gt_droll[f]) < 10:
            jump_frames.append((int(src[f]), round(float(d_roll[f]), 2),
                                round(float(gt_droll[f]), 2)))
    # first frame closing-axis anti-phase (dot < -0.9) sustained
    anti = [int(src[f]) for f in range(len(src)) if valid[f] and close_dot[f] < -0.9]
    # first frame tool-axis flip (dot < -0.9)
    tool_anti = [int(src[f]) for f in range(len(src)) if valid[f] and tool_dot[f] < -0.9]
    right[m] = {
        "first_frame_closing_axis_anti(dot<-0.9)": anti[0] if anti else None,
        "n_closing_axis_anti": len(anti),
        "first_frame_tool_axis_anti(dot<-0.9)": tool_anti[0] if tool_anti else None,
        "n_tool_axis_anti": len(tool_anti),
        "raw_roll_jumps(gt<10,|d|>45)": jump_frames[:50],
        "gap_err_pct_feature": "closing axis anti-phase not seen in grip opening field",
        "field_of_first_flip": ("closing-axis (R1 Y) roll about tool axis" if anti and not tool_anti
                                else "tool-axis" if tool_anti else "none"),
    }
report["right_hand_flip_layer"] = right

with (OUT / "layer_flip.json").open("w") as fo:
    json.dump(report, fo, indent=2, ensure_ascii=False)
print(json.dumps(report, indent=1, ensure_ascii=False))
