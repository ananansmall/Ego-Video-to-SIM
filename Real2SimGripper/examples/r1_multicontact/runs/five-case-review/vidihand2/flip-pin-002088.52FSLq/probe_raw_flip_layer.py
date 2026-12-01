"""Probe ViDiHand2 right-hand raw thumb/index geometry across the flip (F128-F136).

Decides the flip LAYER: is the ~180 deg closing-axis reversal already in the raw
MANO joints3d (thumb/index tips cross the tool axis between frames), or is it
introduced later by the R1 retarget Y-sign correction / orientation build?
Also confirms no missing markers (valid all True) and grip opening continuity.
"""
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
vidi = v["joints3d"][:, :, order]      # MANO order: 0 wrist, 4 thumb_tip, 8 index_tip
src = base["src_frames"]
valid = v["valid"].astype(bool)
print("ViDi valid counts R:", int(valid[:, 1].sum()), "L:", int(valid[:, 0].sum()),
      "-> no missing markers if ==150")
fr = [int(x) for x in sys.argv[1].split(",")]
for f in fr:
    i = int(np.searchsorted(src, f))
    pts = vidi[i, 1]                      # right hand raw MANO, camera frame
    wrist, thumb, index = pts[0], pts[4], pts[8]
    tool = wrist - (wrist)  # placeholder
    # project onto plane normal to the tool axis (GT tool axis of THIS frame)
    import numpy.linalg as la
    # use ViDi's own tool axis derived from raw thumb/index/wrist
    mid = (thumb + index) / 2
    X = mid - wrist; X = X / max(la.norm(X), 1e-9)
    # signed cross: sign of (index - thumb) along (X cross vertical)
    v_open = index - thumb
    # build in-plane basis: z0 = cross(X, [0,1,0] fallback) -> any fixed ref
    ref = np.array([0.0, 1.0, 0.0])
    z0 = np.cross(X, ref)
    if la.norm(z0) < 1e-6:
        z0 = np.cross(X, np.array([1.0, 0.0, 0.0]))
    z0 = z0 / la.norm(z0)
    y0 = np.cross(z0, X)
    signed_y = float(np.dot(v_open, y0))
    signed_z = float(np.dot(v_open, z0))
    gap = abs(lrt._FINGER_GEOM["right"][0][1] - lrt._FINGER_GEOM["right"][2][1])  # ignore
    print(f"F{f:>3} vi_wrist=({wrist[0]:.4f},{wrist[1]:.4f},{wrist[2]:.4f}) "
          f"thumb=({thumb[0]:.4f},{thumb[1]:.4f},{thumb[2]:.4f}) "
          f"index=({index[0]:.4f},{index[1]:.4f},{index[2]:.4f}) "
          f"open_signed_y={signed_y:+.3f} open_signed_z={signed_z:+.3f}")
