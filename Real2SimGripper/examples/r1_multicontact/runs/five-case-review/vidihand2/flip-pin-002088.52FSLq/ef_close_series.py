import sys
from pathlib import Path
import numpy as np
import numpy.linalg as la

sys.path.insert(0, "/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts")
import large_range_track as lrt

FC = "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review"
REF = Path(FC) / "round3/hot3d"
base = np.load(REF / "calibration_gt.npz", allow_pickle=False)
ef = np.load(REF / "ef3r/hands/joint_xyz_cam.npy", allow_pickle=False)
w2c = np.linalg.inv(base["upright_cam_to_world"])
gt = np.einsum("fij,fhkj->fhki", w2c[:, :3, :3], base["gt_world"]) + w2c[:, None, None, :3, 3]


def retarget(joints):
    Rm = np.empty((len(gt), 2, 3, 3)); Rm[:] = np.nan
    for f in range(len(gt)):
        for s in range(2):
            pts = joints[f, s]
            if not np.all(np.isfinite(pts[[0, 4, 8]])):
                continue
            _, R, _ = lrt.mano_gripper_pose(pts[0], pts[4], pts[8], side=("left", "right")[s])
            Rm[f, s] = R
    return Rm


Rg = retarget(gt)
Re = retarget(ef)
fr = [int(x) for x in sys.argv[1].split(",")]
for f in fr:
    tdot = float(np.dot(Re[f, 1][:, 0], Rg[f, 1][:, 0]))
    cdot = float(np.dot(Re[f, 1][:, 1], Rg[f, 1][:, 1]))
    # 1-frame delta of EF3R closing axis (rotation angle between consecutive Y vectors)
    if f > 0:
        prev = Re[f - 1, 1][:, 1]
        curl = float(np.degrees(np.arccos(np.clip(np.dot(prev, Re[f, 1][:, 1]), -1, 1))))
    else:
        curl = float("nan")
    print(f"F{f:>3} EF3R tool_dot {tdot:+.4f} close_dot {cdot:+.4f} dY(1f) {curl:6.2f}deg")
