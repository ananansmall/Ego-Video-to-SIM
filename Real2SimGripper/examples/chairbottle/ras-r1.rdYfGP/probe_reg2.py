"""Pick-window local registration RAS->ef3r + place-site drift assessment."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

out = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/ras-r1.rdYfGP/ras")
m = json.load(open(out / "source_manifest.json"))
ids = np.asarray(m["extrinsic_source_frames"])
ext = np.array([np.loadtxt(out / "extrinsics" / f"{i}.txt") for i in range(len(ids))])
R_ras = np.swapaxes(ext[:, :3, :3], 1, 2)
C_ras = -np.einsum("nij,nj->ni", R_ras, ext[:, :3, 3])
ef = np.load("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/chairbottle/camera/traj_c2w.npy").astype(float)
ag = np.load("/cto_studio/linzhengan/mano_ws/AGILE/output/chairbottle_v2/agile_right_targets_592.npz")


def kabsch(X, Y):
    xm = X.mean(0)
    ym = Y.mean(0)
    H = (X - xm).T @ (Y - ym)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1., 1., d]) @ U.T
    s = float(np.sum((R @ (X - xm).T).T * (Y - ym)) / np.sum((X - xm) ** 2))
    t = ym - s * R @ xm
    err = np.linalg.norm(s * (R @ X.T).T + t - Y, axis=1)
    return s, R, t, err


# Pick window: source frames 0-70 (desk in view).
pick = (ids >= 0) & (ids <= 70)
s, R, t, err = kabsch(C_ras[pick], ef[ids[pick], :3, 3])
rel = np.array([ef[ids[i], :3, :3] @ (R @ R_ras[i]).T for i in np.flatnonzero(pick)])
print(f"pick-window fit (n={int(pick.sum())}): s={s:.3f} pos_p95={np.quantile(err, .95)*1000:.1f}mm "
      f"rot_p95={np.degrees(np.quantile(Rotation.from_matrix(rel).magnitude(), .95)):.1f}deg")

# Where does the ef3r hand think the white-chair place happens, in RAS world?
def ef_to_ras(p):
    return (R.T @ (p - t).T).T / s

place_hand = np.asarray(ag["pos"], float)[560:591]
place_in_ras = ef_to_ras(place_hand)
print("ef3r hand at place window -> RAS world xyz range:")
print("  min", np.round(place_in_ras.min(0), 3), " max", np.round(place_in_ras.max(0), 3))

# RAS geometry anchors from the GLB (node origins in RAS world).
import trimesh
scene = trimesh.load(out / "final_scene.glb", force='scene', process=False)
for node in scene.graph.nodes_geometry:
    pose, _ = scene.graph[node]
    print(f"  node {node}: center={np.round(pose[:3, 3], 3)}")

# Desk-window hand (near grasp) in RAS world for contrast.
pick_hand = np.asarray(ag["pos"], float)[40:60]
pick_in_ras = ef_to_ras(pick_hand)
print("ef3r hand at pick window -> RAS world mean:", np.round(pick_in_ras.mean(0), 3))
