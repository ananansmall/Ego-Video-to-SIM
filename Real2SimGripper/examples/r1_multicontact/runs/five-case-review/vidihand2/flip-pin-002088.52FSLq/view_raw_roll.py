import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts")
import large_range_track as lrt

FC = "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review"
REF = Path(FC) / "round3/hot3d"
VI = Path(FC) / "vidihand2/hot3d-002088.4H9h9Gyv"
base = np.load(REF / "calibration_gt.npz", allow_pickle=False)
v = np.load(VI / "prediction.npz", allow_pickle=False)
identity = json.loads((REF / "source_identity.json").read_text())
order = identity["ordered_mano_raw_indices"]
src = base["src_frames"]
w2c = np.linalg.inv(base["upright_cam_to_world"])
gt = np.einsum("fij,fhkj->fhki", w2c[:, :3, :3], base["gt_world"]) + w2c[:, None, None, :3, 3]
ef = np.load(REF / "ef3r/hands/joint_xyz_cam.npy", allow_pickle=False)
vidi = v["joints3d"][:, :, order]


def retarget(joints):
    P = np.empty((len(src), 2, 3)); Rm = np.empty((len(src), 2, 3, 3)); Q = np.empty((len(src), 2))
    P[:] = np.nan; Rm[:] = np.nan; Q[:] = np.nan
    for f in range(len(src)):
        for s in range(2):
            pts = joints[f, s]
            if not np.all(np.isfinite(pts[[0, 4, 8]])):
                continue
            p, R, q = lrt.mano_gripper_pose(pts[0], pts[4], pts[8], side=("left", "right")[s])
            P[f, s] = p; Rm[f, s] = R; Q[f, s] = q
    return P, Rm, Q


Rg = retarget(gt)[1]
Re = retarget(ef)[1]
Rv = retarget(vidi)[1]


def raw_roll(pts, tool):
    t = pts[4] - pts[0]
    i = pts[8] - pts[0]
    ty = t - np.dot(t, tool) * tool
    y0 = ty / max(np.linalg.norm(ty), 1e-9)
    z0 = np.cross(tool, y0)
    it = i - np.dot(i, tool) * tool
    return np.arctan2(np.dot(it, z0), np.dot(it, y0))


fr = [int(x) for x in sys.argv[1].split(",")]
print("frame GTroll EFroll VIDroll | GTtool EFtool VIDtool | tooldot_ef tooldot_vi")
for f in fr:
    tt = Rg[f, 1][:, 0]
    rg = np.degrees(raw_roll(gt[f, 1], tt))
    re = np.degrees(raw_roll(ef[f, 1], Re[f, 1][:, 0]))
    rv = np.degrees(raw_roll(vidi[f, 1], Rv[f, 1][:, 0]))
    ef_t = Re[f, 1][:, 0]; vi_t = Rv[f, 1][:, 0]
    print(f"{f:>4} {rg:7.1f} {re:7.1f} {rv:7.1f} | "
          f"{str([round(x,2) for x in tt])} {str([round(x,2) for x in ef_t])} {str([round(x,2) for x in vi_t])} | "
          f"{np.dot(ef_t, tt):+.3f} {np.dot(vi_t, tt):+.3f}")
