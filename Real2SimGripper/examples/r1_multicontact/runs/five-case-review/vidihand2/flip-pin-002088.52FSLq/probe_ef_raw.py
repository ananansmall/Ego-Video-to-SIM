"""Probe EF3R right-hand raw thumb/index/open-vector geometry across F60-F90 and F120-F140.

Determines whether EF3R's closing-axis divergence is (a) a raw-MANO-joints roll
that deviates from GT, or (b) the same retarget-degenerate open vector as ViDi.
Also prints GT roll (close axis) to confirm the wrist genuinely rolls there.
"""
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
ef_valid = np.load(REF / "ef3r/hands/valid.npy", allow_pickle=False).astype(bool)


def openvec_stats(pts):
    wrist, thumb, index = pts[0], pts[4], pts[8]
    mid = (thumb + index) / 2
    X = mid - wrist
    nX = la.norm(X)
    if nX < 1e-9:
        return None
    X = X / nX
    v_open = index - thumb
    # open component perpendicular to tool axis (retarget Y basis uses this)
    vp = v_open - np.dot(v_open, X) * X
    spread = la.norm(v_open)          # thumb-index distance (mm)
    perp = la.norm(vp)                # open vector projection magnitude
    return X, v_open, vp, spread, perp


fr = [int(x) for x in sys.argv[1].split(",")]
print("frame meth valid spread_mm perp_mm | GT_close_x GT_close_y GT_close_z | EF_close_x EF_close_y")
for f in fr:
    for name, data, valid in (("GT", gt, None), ("EF", ef, ef_valid)):
        s = 1
        if valid is not None and not valid[f, s]:
            print(f"{f:>4} {name} invalid")
            continue
        pts = data[f, s]
        r = openvec_stats(pts)
        if r is None:
            print(f"{f:>4} {name} degenerate")
            continue
        X, v_open, vp, spread, perp = r
        # closing axis from retarget
        _, R, _ = lrt.mano_gripper_pose(pts[0], pts[4], pts[8], side="right")
        close = R[:, 1]
        if name == "GT":
            gtclose = close
            print(f"{f:>4} {name:>2} spread={spread*1000:6.2f}mm perp={perp*1000:6.2f}mm "
                  f"| GTclose=({close[0]:+.3f},{close[1]:+.3f},{close[2]:+.3f})")
        else:
            print(f"{f:>4} {name:>2} spread={spread*1000:6.2f}mm perp={perp*1000:6.2f}mm "
                  f"| EFclose=({close[0]:+.3f},{close[1]:+.3f},{close[2]:+.3f}) "
                  f"dot_w_GTclose={float(np.dot(close, gtclose)):+.3f}")
