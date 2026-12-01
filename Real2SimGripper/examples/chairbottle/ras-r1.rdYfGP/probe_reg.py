"""Find the similarity (incl. mirror) between RAS room and ef3r world."""
import itertools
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
ef = np.load("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/chairbottle/camera/traj_c2w.npy")[ids].astype(float)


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


for interp in ("c2w", "w2c"):
    if interp == "c2w":
        efR, efC = ef[:, :3, :3], ef[:, :3, 3]
    else:
        efR = np.swapaxes(ef[:, :3, :3], 1, 2)
        efC = -np.einsum("nij,nj->ni", efR, ef[:, :3, 3])
    for signs in itertools.product((1, -1), repeat=3):
        M = np.diag(signs).astype(float)
        s, R, t, err = kabsch(C_ras, efC @ M.T)
        if np.linalg.det(M) < 0:
            rel = np.array([efR[i] @ (R @ M @ R_ras[i] @ M).T for i in range(len(ids))])
        else:
            rel = np.array([efR[i] @ (R @ R_ras[i]).T for i in range(len(ids))])
        rel_ang = Rotation.from_matrix(rel).magnitude()
        print(f"{interp} signs={signs} pos_p95={np.quantile(err, .95)*1000:8.1f}mm "
              f"rot_p95={np.degrees(np.quantile(rel_ang, .95)):7.1f}deg s={s:7.3f}")
