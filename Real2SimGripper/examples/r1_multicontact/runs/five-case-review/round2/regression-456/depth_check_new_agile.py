#!/usr/bin/env python3
"""456 修复后 AGILE 观测 vs RAS 深度逐锚点对拍 — 方法照抄 divergence-456/forensic_reproject.py B2b，
输入换成 round2/pair-fix/456/agile-fixed/aligned 与 bridge pair-new 的标定。只读不改生产产物。
输出：depth_checks_new.csv（同列名，可与 divergence-456/depth_checks.csv 逐锚点对比）。
"""
import csv as _csv
import json
import numpy as np
import trimesh
from pathlib import Path

BASE = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/regression-456'
AGILE = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/pair-fix/456/agile-fixed/aligned'
BRIDGE = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/regression-456/pair-new/bridge'
SCENE = BASE / 'examples/456483158-mobile-grasp/scene_agile/stage-check.6OzjIu/scene'
RAS_NPZ = BASE / 'examples/456483158-mobile-grasp/scene_agile/ras_raw.npz'

geo = json.loads((BRIDGE / 'geometry.json').read_text())
scene = json.loads((SCENE / 'calibration.json').read_text())
K = np.load(AGILE / 'camera_data.npz')['intrinsic'].astype(float)
agile_ids = np.load(AGILE / 'camera_data.npz')['prediction_frame_ids'].astype(int)
T_co = np.load(AGILE / 'object_poses.npz')['object_poses_in_cam'].astype(float)
jcam = np.load(AGILE / 'optimized_mano_joints.npz')['mano_joints'][:, 0].astype(float)
anchors = agile_ids * 3

pair_scale = geo['agile_camera_scale']
s = float(scene['scene_scale'])
wR = np.array(scene['scene_rotation']); off = np.array(scene['scene_translation'])

case = trimesh.load(BRIDGE / 'case_metric.obj', force='mesh', process=False)
V_metric = case.vertices

ras = np.load(RAS_NPZ)
mapf = ras['source_frames'].astype(int)
w2c = ras['w2c'].astype(float)
camR = np.transpose(w2c[:, :3, :3], (0, 2, 1))
camC = -np.einsum('fij,fj->fi', camR, w2c[:, :3, 3])
R_wc_map = wR @ camR
C_wc_map = s * (camC @ wR.T) + off
mi = np.searchsorted(mapf, anchors)
assert np.array_equal(mapf[mi], anchors), 'AGILE anchors must be RAS map frames'

ras_depth = ras['depth'].astype(float)
ras_H, ras_W = ras_depth.shape[1:]

def ras_depth_at(map_idx, uv_norm):
    x = uv_norm[:, 0] * (ras_W / 720.0)
    y = uv_norm[:, 1] * (ras_H / 1280.0)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < ras_W - 1) & (y0 < ras_H - 1)
    out = np.full(len(uv_norm), np.nan)
    if ok.any():
        fx = x[ok] - x0[ok]; fy = y[ok] - y0[ok]
        d = ras_depth[map_idx]
        v = ((1-fy)*(1-fx)*d[y0[ok], x0[ok]] + (1-fy)*fx*d[y0[ok], x0[ok]+1] +
             fy*(1-fx)*d[y0[ok]+1, x0[ok]] + fy*fx*d[y0[ok]+1, x0[ok]+1])
        out[ok] = v
    return out

rows = []
print('pair_scale=%.6f scene_scale=%.6f mesh extent_mm=%s' % (pair_scale, s, (1000*case.extents).round(2).tolist()))
print('frame, 物体质心 AGILE vs RAS (差), 拇j4, 食j8, 腕j0 —— 正差=AGILE 偏近')
for i, f in enumerate(anchors):
    def ag_z_px(pts):
        z = pts[:, 2]
        uv = (K @ pts.T).T
        uv = uv[:, :2] / z[:, None]
        return z * pair_scale * 1000, uv
    zc_obj, uv_obj = ag_z_px(np.stack([T_co[i, :3, 3]]))
    z_obj = zc_obj[0]; uv_obj = uv_obj[0]
    zj, uvj2 = ag_z_px(jcam[i])
    dr_obj = ras_depth_at(mi[i], uv_obj[None])[0]
    dr_j = ras_depth_at(mi[i], uvj2)
    row = dict(frame=int(f),
               obj_z_agile_mm=z_obj, obj_z_ras_mm=dr_obj * s * 1000,
               thumb_z_agile_mm=zj[4], thumb_z_ras_mm=dr_j[4] * s * 1000,
               index_z_agile_mm=zj[8], index_z_ras_mm=dr_j[8] * s * 1000,
               wrist_z_agile_mm=zj[0], wrist_z_ras_mm=dr_j[0] * s * 1000)
    rows.append(row)
    fmt = lambda a, b: 'NaN' if not np.isfinite(b) else f'{a:.0f}/{b:.0f}({a-b:+.0f})'
    print(f'F{f:3d} 物体 {fmt(z_obj, row["obj_z_ras_mm"])}  拇j4 {fmt(zj[4], row["thumb_z_ras_mm"])}  食j8 {fmt(zj[8], row["index_z_ras_mm"])}  腕j0 {fmt(zj[0], row["wrist_z_ras_mm"])}')

with (OUT / 'depth_checks_new.csv').open('w', newline='') as fh:
    wtr = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    wtr.writeheader(); wtr.writerows(rows)

dz = [r['obj_z_agile_mm'] - r['obj_z_ras_mm'] for r in rows if np.isfinite(r['obj_z_ras_mm'])]
print('\n物体锚点深度差(A-R) mm: p50=%.0f  max|d|=%.0f  可判锚点 %d/20' % (np.median(dz), max(abs(d) for d in dz), len(dz)))
bad = [r['frame'] for r in rows if np.isfinite(r['obj_z_ras_mm']) and abs(r['obj_z_agile_mm']-r['obj_z_ras_mm']) > 50]
print('|差|>50mm 的锚点帧:', bad)
