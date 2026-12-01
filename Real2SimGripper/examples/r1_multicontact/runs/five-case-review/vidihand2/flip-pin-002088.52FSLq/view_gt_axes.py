import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts")
from large_range_track import GRIP_INNER_K, mano_gripper_pose

FC = "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review"
REF = Path(FC) / "round3/hot3d"
VI = Path(FC) / "vidihand2/hot3d-002088.4H9h9Gyv"
base = np.load(REF / "calibration_gt.npz", allow_pickle=False)
v = np.load(VI / "prediction.npz", allow_pickle=False)
identity = json.loads((REF / "source_identity.json").read_text())
order = identity["ordered_mano_raw_indices"]
w2c = np.linalg.inv(base["upright_cam_to_world"])
gt = np.einsum("fij,fhkj->fhki", w2c[:, :3, :3], base["gt_world"]) + w2c[:, None, None, :3, 3]
ef = np.load(REF / "ef3r/hands/joint_xyz_cam.npy", allow_pickle=False)
vidi = v["joints3d"][:, :, order]
src = base["src_frames"]


def retarget(joints):
    P = np.empty((len(src), 2, 3)); Rm = np.empty((len(src), 2, 3, 3)); Q = np.empty((len(src), 2))
    P[:] = np.nan; Rm[:] = np.nan; Q[:] = np.nan
    for f in range(len(src)):
        for s in range(2):
            pts = joints[f, s]
            if not np.all(np.isfinite(pts[[0, 4, 8]])):
                continue
            p, R, q = mano_gripper_pose(pts[0], pts[4], pts[8], side=("left", "right")[s])
            P[f, s] = p; Rm[f, s] = R; Q[f, s] = q
    return P, Rm, Q


Pg, Rg, Qg = retarget(gt)
Pe, Re, _ = retarget(ef)
Pv, Rv, _ = retarget(vidi)

fr = [int(x) for x in sys.argv[1].split(",")]
print("frame side src->gt closeX closeY closeZ toolX toolY toolZ gap_gt")
for f in fr:
    s = 1
    gc = Rg[f, s][:, 1]; tc = Rg[f, s][:, 0]
    ec = Re[f, s][:, 1]; eX = Re[f, s][:, 0]
    vc = Rv[f, s][:, 1]; vX = Rv[f, s][:, 0]
    gap = abs(Qg[f, s]) * 1000 * GRIP_INNER_K
    print(f"{f:>4} GT  close {gc[0]:+.3f} {gc[1]:+.3f} {gc[2]:+.3f}  tool {tc[0]:+.3f} {tc[1]:+.3f} {tc[2]:+.3f}  gap {gap:5.1f}")
    print(f"     EF3R close {ec[0]:+.3f} {ec[1]:+.3f} {ec[2]:+.3f}  tool {eX[0]:+.3f} {eX[1]:+.3f} {eX[2]:+.3f}")
    print(f"     ViDi close {vc[0]:+.3f} {vc[1]:+.3f} {vc[2]:+.3f}  tool {vX[0]:+.3f} {vX[1]:+.3f} {vX[2]:+.3f}")
