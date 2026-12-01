#!/usr/bin/env python3
"""五条统一逐帧回投检查（与 divergence-456/ep4 取证同一方法，推广到五条）。

每条把 pair 目标（指垫、物体网格、retarget 轨迹）与原手观测投回原片/相机，
对照独立证据（掩码、RAS/原始深度），给出第一个可确定的偏离帧与层级。
输入不全的样本如实标 BLOCKED 并写明缺哪路观测。

用法: python reproject_five_cases.py <case ...>   （缺省全跑可跑的）
"""
import csv
import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

BASE = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/pair-fix/check'
PAD_FWD = 0.0369          # scripts/robotwin_r1_duck_grasp.py:68
GRIP_MAX, FINGER_BASE_DIST, W_Y = 0.05, 0.026906, 5.0

MASK_MARGIN = 800


def mask_field(mask):
    h, w = mask.shape
    canvas = np.ones((h + 2 * MASK_MARGIN, w + 2 * MASK_MARGIN), np.uint8)
    canvas[MASK_MARGIN:MASK_MARGIN + h, MASK_MARGIN:MASK_MARGIN + w][mask] = 0
    return cv2.distanceTransform(canvas, cv2.DIST_L2, 3), MASK_MARGIN


def px_dist(fieldM, uv):
    field, M = fieldM
    uv = np.asarray(uv, float)
    out = np.full(len(uv), np.nan)
    ok = np.isfinite(uv).all(1)
    if ok.any():
        x = np.clip(np.round(uv[ok, 0]).astype(int) + M, 0, field.shape[1] - 1)
        y = np.clip(np.round(uv[ok, 1]).astype(int) + M, 0, field.shape[0] - 1)
        out[ok] = field[y, x]
    return out


def in_frame(uv, w, h):
    uv = np.asarray(uv, float)
    return np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)


def svd_gripper_pose(wrist, f1, f2, prefix='right'):
    v = f2 - f1
    dist = float(np.linalg.norm(v))
    jv = max(0.0, min(GRIP_MAX, (dist - FINGER_BASE_DIST) / 2))
    pointing = (f1 + f2) / 2 - wrist
    pointing = pointing / max(np.linalg.norm(pointing), 1e-6)
    opening = (1.0 if prefix == 'right' else -1.0) * v / max(dist, 1e-6)
    A = np.column_stack([np.eye(3)[0], np.eye(3)[1]]) @ np.diag([1.0, W_Y])
    B = np.column_stack([pointing, opening]) @ np.diag([1.0, W_Y])
    U, S, Vt = np.linalg.svd(A @ B.T)
    R = Vt.T @ np.diag([1., 1., np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    mid = (np.array([0., -FINGER_BASE_DIST / 2, 0.]) + np.array([0., 1., 0.]) * jv
           + np.array([0., FINGER_BASE_DIST / 2, 0.]) + np.array([0., 1., 0.]) * jv) / 2
    return (f1 + f2) / 2 - R @ mid, R, jv


def first_frame(rows, key, thresh, min_valid=1):
    vals = [(r['frame'], r[key]) for r in rows if r.get(key) is not None
            and np.isfinite(r[key])]
    return next((f for f, v in vals if v > thresh), None)


def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'frame', k))
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
def check_456(pair_path, aligned_dir, tag, out_dir):  # pair_path 可为 None（仅锚点级）
    """456：锚点手物 2D/深度对拍 + 10Hz pad/物体掩码回投。"""
    geo = json.loads((BASE / 'examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined/geometry.json').read_text())
    ras = np.load(BASE / 'examples/456483158-mobile-grasp/scene_agile/ras_raw.npz')
    mapf = ras['source_frames'].astype(int)
    depth = ras['depth'].astype(float)
    H, W = depth.shape[1:]
    s = geo['scene_scale']
    ps = geo['agile_camera_scale']
    ras_conf = ras['confidence']
    cam = np.load(aligned_dir / 'camera_data.npz')
    K = cam['intrinsic'].astype(float)
    ids = cam['prediction_frame_ids'].astype(int)
    anchors = ids * 3
    T_co = np.load(aligned_dir / 'object_poses.npz')['object_poses_in_cam'].astype(float)
    jcam = np.load(aligned_dir / 'optimized_mano_joints.npz')['mano_joints'][:, 0].astype(float)
    # 世界系映射（与 build_paired_scene 一致），用于判物体是否仍贴支撑面
    w2c = ras['w2c']
    camR = np.transpose(w2c[:, :3, :3], (0, 2, 1))
    camC = -np.einsum('fij,fj->fi', camR, w2c[:, :3, 3])
    wR = np.asarray(geo['scene_rotation'])
    off = np.asarray(geo['scene_translation'])
    R_wc = wR @ camR
    C_wc = s * (camC @ wR.T) + off
    table_z = geo['supports']['table']['center'][2]
    pair = np.load(pair_path, allow_pickle=False) if pair_path is not None else None
    fr = pair['src_frames'].astype(int) if pair is not None else None
    mesh = trimesh.load(BASE / 'examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2/scene_assets/case_metric.obj', force='mesh', process=False)
    V = mesh.vertices
    mk = np.load(BASE / 'examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2/source_right_hand_masks_10hz.npz')
    mframes, masks = mk['source_frames'].astype(int), mk['masks'].astype(bool)
    MASK_DIR = Path('/cto_studio/linzhengan/mano_ws/AGILE/output/456483158/seq_ef3r/mask')

    def agile_mask(f, kind):
        p = MASK_DIR / kind / f'{f // 3:05d}.png'
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        return (cv2.resize(m, (720, 1280), interpolation=cv2.INTER_NEAREST) > 0) if m is not None else None

    rows_a = []
    for i, f in enumerate(anchors):
        mi = int(np.searchsorted(mapf, f))
        d = depth[mi]
        hm = agile_mask(f, 'hand')
        om = agile_mask(f, 'om') if False else agile_mask(f, 'object')
        hmf = mask_field(hm) if hm is not None and hm.any() else None
        uvj_raw = (K @ jcam[i].T).T
        zj = uvj_raw[:, 2]
        uvj = uvj_raw[:, :2] / uvj_raw[:, 2:3]
        jd = px_dist(hmf, uvj[[0, 4, 8]]) if hmf else np.full(3, np.nan)
        omf = mask_field(om) if om is not None and om.any() else None
        Vc = V @ T_co[i, :3, :3].T + T_co[i, :3, 3]
        uvo = (K @ Vc.T).T
        uvo = uvo[:, :2] / uvo[:, 2:3]
        zc = Vc[:, 2]
        ins = om[np.clip(np.round(uvo[:, 1]).astype(int), 0, 1279), np.clip(np.round(uvo[:, 0]).astype(int), 0, 719)] if om is not None else None
        cen_uv = uvo.mean(0)
        cen_px = px_dist(omf, cen_uv[None])[0] if omf else np.nan
        dr = np.full(len(zc), np.nan)
        x = np.clip(np.round(uvo[:, 0] * (W / 720.)).astype(int), 0, W - 1)
        y = np.clip(np.round(uvo[:, 1] * (H / 1280.)).astype(int), 0, H - 1)
        dr = d[y, x] * s * 1000
        drj = np.full(3, np.nan)
        for k, j in enumerate((0, 4, 8)):
            xx = np.clip(np.round(uvj[j, 0] * (W / 720.)).astype(int), 0, W - 1)
            yy = np.clip(np.round(uvj[j, 1] * (H / 1280.)).astype(int), 0, H - 1)
            drj[k] = d[yy, xx] * s * 1000
        # RAS 深度在物体掩码像素处的有效率（<200 视为该锚点深度对拍不可用：
        # VGGT 对小/动态物体渗漏背景，实测 F120/F135）
        conf_r = cv2.resize(ras_conf[mi].astype(float), (720, 1280), interpolation=cv2.INTER_NEAREST)
        om_metric = (om & (cv2.resize(d, (720, 1280), interpolation=cv2.INTER_NEAREST) > 0) & (conf_r > 1.5)) if om is not None else None
        mi_ = mi
        aR = R_wc[mi_] @ T_co[i, :3, :3]
        aP = C_wc[mi_] + ps * np.einsum('ij,j->i', R_wc[mi_], T_co[i, :3, 3])
        obj_bottom = float(np.min(V @ aR[2]) + aP[2])
        rows_a.append(dict(frame=int(f),
                           hand2d_wrist_px=jd[0], hand2d_thumb_px=jd[1], hand2d_index_px=jd[2],
                           obj_centroid_to_mask_px=cen_px,
                           obj_vert_inside_frac=float(np.mean(ins)) if ins is not None else np.nan,
                           obj_depth_diff_mm=float(np.nanmedian((zc * ps * 1000) - dr)),
                           hand_depth_diff_mm=float(np.nanmedian((zj[[0, 4, 8]] * ps * 1000) - drj)),
                           obj_depth_valid_px=int(om_metric.sum()) if om_metric is not None else 0,
                           obj_bottom_vs_table_mm=float(1000 * (obj_bottom - table_z))))
    # 10Hz pair-level rows
    rows_w = []
    if pair is None:
        write_csv(out_dir / f'456_{tag}_anchors.csv', rows_a)
        obs_first = next((r['frame'] for r in rows_a
                          if (r['obj_depth_valid_px'] >= 200 and abs(r['obj_depth_diff_mm']) > 60)
                          or (r['frame'] >= 71 and abs(r['obj_bottom_vs_table_mm']) <= 60
                              and abs(r['hand_depth_diff_mm']) > 100)), None)
        ok_obj = [abs(r['obj_depth_diff_mm']) for r in rows_a if r['obj_depth_valid_px'] >= 200]
        return dict(case=f'456-{tag}', observation_level_first_frame=obs_first,
                    anchor_depth_p95_abs_obj_mm=float(np.nanquantile(ok_obj, .95)) if ok_obj else None,
                    anchor_depth_p95_abs_hand_mm=float(np.nanquantile(np.abs([r['hand_depth_diff_mm'] for r in rows_a if r['frame'] >= 71 and abs(r['obj_bottom_vs_table_mm']) <= 60]), .95)))
    for f in mframes[mframes <= fr[-1]]:
        i = int(np.searchsorted(fr, f))
        hm = masks[np.searchsorted(mframes, f)]
        om = agile_mask(f, 'object')
        hmf = mask_field(hm)
        R, C = pair['R_c2w'][i], pair['t_c2w'][i]
        def proj(X):
            Xc = (np.atleast_2d(X) - C) @ R
            uv = (K @ Xc.T).T
            return uv[:, :2] / uv[:, 2:3]
        pd = px_dist(hmf, proj(pair['T_world_pad'][i, :3, 3]))[0]
        prd = px_dist(hmf, proj(pair['T_world_pad_retarget'][i, :3, 3]))[0]
        Wv = V @ pair['T_world_object'][i, :3, :3].T + pair['T_world_object'][i, :3, 3]
        cen_uv = proj(pair['T_world_object'][i, :3, 3])[0]
        omf = mask_field(om) if om is not None and om.any() else None
        cen_px = px_dist(omf, cen_uv[None])[0] if omf is not None else np.nan
        rows_w.append(dict(frame=int(f), pad_to_hand_px=pd, padret_to_hand_px=prd,
                           obj_centroid_to_mask_px=cen_px))
    write_csv(out_dir / f'456_{tag}_anchors.csv', rows_a)
    write_csv(out_dir / f'456_{tag}_window10hz.csv', rows_w)
    # 判据（与 divergence-456 的可信集一致）：
    #   物体深度：仅在该锚点 RAS 深度于物体掩码处有效像素 ≥200 时采信；
    #   手深度：仅 PICK 接触段（60..124，手贴盒/桌、背景即接触面）采信，
    #   其余帧手像素深度为背景读数（实测 F0-45 −65..−277mm）。
    # 手深度只在接触段采信（PICK 起 F71 之后、且物体仍贴桌 → 手贴盒/桌，
    # 手像素的背景=接触面，深度对拍可信）；F0-45 手悬空、深度为背景读数
    # （实测 −65..−277mm），F120 起物体离桌（底 +189mm）同样不可信。
    obs_first = next((r['frame'] for r in rows_a
                      if (r['obj_depth_valid_px'] >= 200 and abs(r['obj_depth_diff_mm']) > 60)
                      or (r['frame'] >= 71 and abs(r['obj_bottom_vs_table_mm']) <= 60
                          and abs(r['hand_depth_diff_mm']) > 100)), None)
    # pair 级判据：pad→手掩码只在 pair 自身登记的编辑带（contact_blend>0）内
    # 采信——编辑带外 pad==retarget（A 模式断言管），带内才是写入 pad 的责任区；
    # 物体质心→掩码全程采信（物体始终应有可见证据）。
    if rows_w:
        # pad→手掩码的采信窗 = 接触证据窗 [64,242]（divergence-456 的检查窗
        # F64-90 起、到 release 242）：approach 段 pad 先于手到达物体，距离
        # 天然大；接触窗内 pad 必须贴手掩码。
        bl = np.asarray(pair['contact_blend']) > 0
        bframes = np.asarray(pair['src_frames']).astype(int)[bl]
        blend_span = (int(bframes.min()), int(bframes.max())) if len(bframes) else (0, 0)
        scope = (64, min(242, blend_span[1]))
        in_scope = [r for r in rows_w if scope[0] <= r['frame'] <= scope[1]]
        pf_pad = first_frame(in_scope, 'pad_to_hand_px', 60)
        pf_obj = first_frame([r for r in rows_w if r.get('obj_centroid_to_mask_px') is not None],
                             'obj_centroid_to_mask_px', 60)
        pair_first = min([x for x in (pf_pad, pf_obj) if x is not None], default=None)
        pair_scope = list(scope)
    else:
        pair_first, pair_scope = None, None
    ok_obj = [abs(r['obj_depth_diff_mm']) for r in rows_a if r['obj_depth_valid_px'] >= 200]
    return dict(case=f'456-{tag}', observation_level_first_frame=obs_first,
                pair_level_first_frame=pair_first, pair_level_scope=scope, pair_blend_span=blend_span,
                anchor_depth_p95_abs_obj_mm=float(np.nanquantile(ok_obj, .95)) if ok_obj else None,
                anchor_depth_p95_abs_hand_mm=float(np.nanquantile(np.abs([r['hand_depth_diff_mm'] for r in rows_a if r['frame'] >= 71 and abs(r['obj_bottom_vs_table_mm']) <= 60]), .95)),
                obj_depth_valid_frames=len(ok_obj),
                pad_to_hand_p95_px=float(np.nanquantile([r['pad_to_hand_px'] for r in rows_w], .95)) if rows_w else None)


# ---------------------------------------------------------------------------
def check_ep4(pair_path, tag, out_dir):
    """ep4：链自洽 + 烧瓶掩码/深度真值对拍 + pad vs retarget。"""
    RUN = BASE / 'examples/egoexplore/ep4/runs/source-small-flask-20261117'
    RUPM = 0.5894632847209771
    T = np.load(RUN / 'tracking/source_right_wrist_ras_metric.npz')
    C = np.load(RUN / 'camera/dense/camera_poses_ras.npz')
    M = np.load(RUN / 'masks/sam3_tracker_point_track/small_flask_point_track.npz')
    K = C['intrinsic'].astype(float)
    w2c = C['w2c'].astype(float)
    fr_t = T['source_frames'].astype(int)
    i_of = {f: i for i, f in enumerate(fr_t)}
    P = np.load(pair_path, allow_pickle=False)
    fr = P['src_frames'].astype(int)
    V = trimesh.load(RUN / 'r1_parent/source_pair/small_flask_textured_metric.glb', force='mesh', process=False).vertices
    mesh_c = trimesh.load(RUN / 'r1_parent/source_pair/small_flask_textured_metric.glb', force='mesh', process=False).centroid
    RAS = BASE / 'examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954-stage3-recovery/ras'
    KF = [0, 77, 155, 233, 310, 388, 466, 543, 621, 699, 777, 854]

    def proj(X, R, t):
        Xc = np.asarray(X, float) * RUPM @ R.T + t
        uv = (K @ Xc.T).T
        return uv[:, :2] / uv[:, 2:3], Xc[:, 2]

    # 方法更正（对 divergence-ep4 D2 同样适用）：dense 相机按 tracking 稀疏帧
    # 网格索引（source_frames==tracking 帧），逐帧投影必须用 i_of[f] 对应的相机，
    # 不能用 pair 帧序号直接下标（fr_p=531..840 连续，fr_t=518..850 散点）。
    rows = []
    for i, f in enumerate(fr):
        j = i_of.get(int(f))
        if j is None:
            rows.append(dict(frame=int(f), note='no dense camera at this source frame'))
            continue
        R, t = w2c[j, :3, :3], w2c[j, :3, 3]
        Wv = V @ P['T_world_object'][i, :3, :3].T + P['T_world_object'][i, :3, 3]
        uv_o, z_o = proj(Wv, R, t)
        cen_uv, cen_z_ras = proj(P['T_world_object'][i, :3, 3][None], R, t)
        cen_z = cen_z_ras / RUPM          # RAS units -> metres
        mk = M['masks'][i].astype(bool)
        cen_px = np.nan
        if mk.any():
            cen_px = px_dist(mask_field(mk), cen_uv)[0]
        hand_ok = np.nan
        if j is not None and T['valid'][j]:
            uvw, _ = proj(T['world_joints'][j], w2c[j, :3, :3], w2c[j, :3, 3])
            hand_ok = float(np.median(np.linalg.norm(uvw - T['uv_px'][j], axis=1)))
        rows.append(dict(frame=int(f), obj_centroid_to_mask_px=float(cen_px) if np.isfinite(cen_px) else None,
                         obj_z_mm=float(cen_z[0] * 1000) if np.isfinite(cen_z[0]) else None,
                         chain_selfcheck_px=hand_ok if np.isfinite(hand_ok) else None,
                         observed_mask=int(mk.sum())))
    # 深度对拍（4 个窗内 RAS 关键帧）+ 真值质心
    depth_rows = []
    for kf, f in [(7, 543), (8, 621), (9, 699), (10, 777)]:
        dp = cv2.imread(str(RAS / f'depth/{kf}.png'), cv2.IMREAD_UNCHANGED).astype(float)
        i = int(np.searchsorted(fr, f))
        mk = M['masks'][i].astype(bool)
        dm = dp[mk] / 1000. / RUPM
        cen_uv, cen_z = proj(P['T_world_object'][i, :3, 3][None], w2c[i, :3, :3], w2c[i, :3, 3])
        Wv = V @ P['T_world_object'][i, :3, :3].T + P['T_world_object'][i, :3, 3]
        cen = (P['T_world_object'][i, :3, :3] @ mesh_c + P['T_world_object'][i, :3, 3])
        # 世界系真值（掩码中位反投影，与 divergence-ep4 D3c 同法，同帧相机）
        ys, xs = np.nonzero(mk)
        d_m = dp[ys, xs] / 1000. / RUPM
        rays = np.c_[xs, ys, np.ones(len(xs))] @ np.linalg.inv(K).T
        Xc_ras = rays * (d_m * RUPM)[:, None]
        Xw = (Xc_ras - w2c[i_of[f], :3, 3]) @ w2c[i_of[f], :3, :3] / RUPM
        true_p = np.median(Xw, axis=0)
        depth_rows.append(dict(frame=int(f), flask_depth_ras_mm=float(np.median(dm) * 1000),
                               pair_obj_cam_z_mm=float(cen_z[0] * 1000),
                               obj_cam_depth_diff_mm=float((cen_z[0] - np.median(dm)) * 1000),
                               pair_mesh_centroid=list(np.round(cen, 4).tolist()),
                               true_centroid_world=list(np.round(true_p, 4).tolist()),
                               pair_origin_world=list(np.round(P['T_world_object'][i, :3, 3], 4).tolist()),
                               centroid_vs_truth_world_mm=float(np.linalg.norm(cen - true_p) * 1000),
                               origin_vs_truth_world_mm=float(np.linalg.norm(P['T_world_object'][i, :3, 3] - true_p) * 1000)))
    write_csv(out_dir / f'ep4_{tag}_frames.csv', rows)
    write_csv(out_dir / f'ep4_{tag}_depth.csv', depth_rows)
    return dict(case=f'ep4-{tag}',
                chain_selfcheck_p95_px=float(np.nanquantile([r['chain_selfcheck_px'] for r in rows if r.get('chain_selfcheck_px') is not None], .95)),
                n_frames_with_camera=sum(1 for r in rows if 'obj_centroid_to_mask_px' in r),
                centroid_mask_p50_px=float(np.nanmedian([r['obj_centroid_to_mask_px'] for r in rows if r.get('obj_centroid_to_mask_px') is not None])),
                depth_keyframes=depth_rows,
                pair_level_first_frame=first_frame([r for r in rows if 'obj_centroid_to_mask_px' in r], 'obj_centroid_to_mask_px', 60))


# ---------------------------------------------------------------------------
def check_hoi4d(out_dir):
    """HOI4D：手关节回投 vs 原始深度 + pair pad/物体 vs 手/深度。"""
    AU = BASE / 'examples/r1_multicontact/runs/humannet-alignment-20261117/source_audit'
    hand = np.load(AU / 'metric_hawor_hand.npz', allow_pickle=False)
    # HaWoR 像素约定：img_focal（hawor_results npz）+ center(960,540)，非 pnp K
    obs = np.load(Path('/cto_studio/linzhengan/mano_ws/output/mano/_buff_hoi4d/ZY20210800001_H1_C5_N15_S57_s03_T1/reconstruction/hawor_results_0_300.npz'), allow_pickle=False)
    hawor_focal = float(obs['img_focal'])
    hawor_center = np.array([960., 540.])
    pnp = np.load(AU / 'metric_camera_pnp.npz', allow_pickle=False)
    PKG = BASE / 'examples/r1_multicontact/runs/humannet-alignment-20261117/hoi4d-clearance-guard/after'
    P = np.load(PKG / 'paired_targets.npz', allow_pickle=False)
    _mesh = trimesh.load(PKG.parent / 'carton_collision.obj', force='mesh', process=False)
    # 碰撞代理只有 8 个顶点：采样表面 400 点做深度对拍
    V = _mesh.sample(400)
    fr_p = P['src_frames'].astype(int)
    fr_h = hand['source_frames'].astype(int)
    i_of = {f: i for i, f in enumerate(fr_h)}
    DEPTH = Path('/cto_studio/linzhengan/dataset/hoi4d/extracted/ZY20210800001_H1_C5_N15_S57_s03_T1/raw_depth')
    rows = []
    for i, f in enumerate(fr_p):
        j = i_of.get(int(f))
        row = dict(frame=int(f))
        if j is not None and hand['valid'][j]:
            T_fc = hand['T_fixture_from_camera'][j]
            K = hand['K']
            # 注意：joints_metric_camera_m 的腕深度按构造已钉到 raw_depth
            # （metric_hawor_hand.py 的配准步骤），对腕不独立；有信息的量是
            # HaWoR 模型原始腕深度 vs 配准深度（=模型深度误差量化）。
            hawor_uv = hand['joints_hawor_camera_m'][j, 0, :2] * hawor_focal / hand['joints_hawor_camera_m'][j, 0, 2] + hawor_center
            row['wrist_uv_selfcheck_px'] = float(np.linalg.norm(hawor_uv - hand['wrist_source_pixel'][j]))
            row['hawor_wrist_depth_m'] = float(hand['joints_hawor_camera_m'][j, 0, 2])
            row['registered_wrist_depth_m'] = float(hand['wrist_depth_measurement_m'][j])
            dp = cv2.imread(str(DEPTH / f'{int(f):05d}.png'), cv2.IMREAD_UNCHANGED).astype(float) / 1000.
            u, v = np.rint(hand['wrist_source_pixel'][j]).astype(int)
            if 0 <= u < dp.shape[1] and 0 <= v < dp.shape[0]:
                patch = dp[max(v - 3, 0):v + 4, max(u - 3, 0):u + 4]
                cand = patch[(patch > .3) & (patch < 2.5)]
                if len(cand):
                    row['raw_depth_at_wrist_m'] = float(np.median(cand))
                    row['hawor_depth_error_mm'] = float((hand['joints_hawor_camera_m'][j, 0, 2] - np.median(cand)) * 1000)
            # pad vs hand
            row['pad_to_wrist_mm'] = float(np.linalg.norm(P['T_world_pad'][i, :3, 3] - hand['joints_fixture_world_m'][j][0]) * 1000)
            # 物体深度对拍（fixture 世界 → 相机 → raw_depth 采样）
            T_cf = np.linalg.inv(T_fc)
            R, tv = T_cf[:3, :3], T_cf[:3, 3]
            Wc = V @ P['T_world_object'][i, :3, :3].T + P['T_world_object'][i, :3, 3]
            Xc_o = Wc @ R.T + tv
            uv_o = (K @ Xc_o.T).T
            uv_o = uv_o[:, :2] / uv_o[:, 2:3]
            fin = in_frame(uv_o, dp.shape[1], dp.shape[0])
            if fin.sum() > 20:
                xs = np.clip(np.round(uv_o[fin, 0]).astype(int), 0, dp.shape[1] - 1)
                ys = np.clip(np.round(uv_o[fin, 1]).astype(int), 0, dp.shape[0] - 1)
                dvals = dp[ys, xs]
                ok = (dvals > .3) & (dvals < 2.5)
                row['obj_proj_valid_verts'] = int(fin.sum())
                row['obj_depth_valid_samples'] = int(ok.sum())
                if ok.sum() > 20:
                    row['obj_depth_diff_mm'] = float((np.median(Xc_o[fin, 2][ok]) - np.median(dvals[ok])) * 1000)
        rows.append(row)
    write_csv(out_dir / 'hoi4d_frames.csv', rows)
    valid = [r for r in rows if 'obj_depth_diff_mm' in r]
    static = [r for r in valid if r['frame'] < 56 or r['frame'] > 174]
    return dict(case='hoi4d',
                hand_uv_selfcheck_p95_px=float(np.nanquantile([r['wrist_uv_selfcheck_px'] for r in rows if 'wrist_uv_selfcheck_px' in r], .95)),
                hawor_wrist_depth_error_p95_mm=float(np.nanquantile(np.abs([r['hawor_depth_error_mm'] for r in rows if 'hawor_depth_error_mm' in r]), .95)),
                obj_depth_valid_frames=int(sum(1 for r in rows if 'obj_depth_diff_mm' in r)),
                obj_depth_diff_p95_mm_all=float(np.nanquantile([r['obj_depth_diff_mm'] for r in valid], .95)),
                obj_depth_diff_p95_mm_static=float(np.nanquantile([r['obj_depth_diff_mm'] for r in static], .95)) if static else None,
                obj_depth_first_div_frame_static=next((r['frame'] for r in static if r['obj_depth_diff_mm'] > 60), None),
                hawor_depth_first_div_frame=next((r['frame'] for r in rows if 'hawor_depth_error_mm' in r and abs(r['hawor_depth_error_mm']) > 150), None),
                n_frames=int(len(rows)), n_hand_valid=sum(1 for r in rows if 'pad_to_wrist_mm' in r))


# ---------------------------------------------------------------------------
def check_chairbottle(out_dir):
    """Chairbottle：相机配准未验证→图像回投 BLOCKED；做组合校验与事件窗对照。"""
    PKG = BASE / 'examples/r1_multicontact/runs/pixel-umi-ear-20261118/chair_joint_seat/package'
    P = np.load(PKG / 'paired_targets.npz', allow_pickle=False)
    fr = P['src_frames'].astype(int)
    comp = np.abs(P['T_world_gripper'] @ P['T_gripper_object'] - P['T_world_object'])
    pad_off = P['T_world_pad'][:, :3, 3] - P['T_world_gripper'][:, :3, 3]
    expect = PAD_FWD * P['T_world_gripper'][:, :3, 0]
    off_err = np.linalg.norm(pad_off - expect, axis=1) * 1000
    grip = P['grip'][:, 0]
    closed_first = int(fr[np.flatnonzero(grip < .02)[0]]) if (grip < .02).any() else None
    result = dict(case='chairbottle', blocked_routes=[
        '经验证的相机→世界配准缺失（geometry.json 自述 source camera registration not verified）→ pair 无法回投原片',
        'pair 世界系内无独立手观测路由（A-plan.npz 仅 IK 关节/base_se2）',
        '无独立物体观测轨迹（package objects={}）'],
        composition_max_err_mm=float(np.abs(comp[:, :3, 3]).max() * 1000),
        pad_tool_offset_err_p95_mm=float(np.quantile(off_err, .95)),
        pad_tool_offset_err_max_mm=float(off_err.max()),
        grip_first_below_20mm_frame=closed_first,
        registered_source_windows=json.loads((PKG / 'geometry.json').read_text())['source_timing_evidence']['reviewed_source_windows'])
    (out_dir / 'chairbottle_checks.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


# ---------------------------------------------------------------------------
def check_hot3d(out_dir):
    """HOT3D：tar 官方物体位姿/手腕 vs pair（3D 级）；鱼眼图像回投未实现→BLOCKED。"""
    clip = Path('/cto_studio/linzhengan/dataset/hot3d/train_aria/clip-002088.tar')
    fk = json.loads((BASE / 'examples/r1_multicontact/runs/humannet-alignment-20261117/render/ik_comparison/fk_comparison.json').read_text())
    frames = list(range(150))
    mug, wrist = [], []
    with tarfile.open(clip) as tar:
        for row in frames:
            obj = json.load(tar.extractfile(f'{row:06d}.objects.json'))
            e = next(x for g in obj.values() for x in g if str(x['object_uid']) == '117658302265452')
            q = np.asarray(e['T_world_from_object']['quaternion_wxyz'], float)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            T[:3, 3] = e['T_world_from_object']['translation_xyz']
            mug.append(T)
            h = json.load(tar.extractfile(f'{row:06d}.hands.json'))['right']['umetrack_pose']['T_world_from_wrist']
            q = np.asarray(h['quaternion_wxyz'], float)
            Tw = np.eye(4)
            Tw[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            Tw[:3, 3] = h['translation_xyz']
            wrist.append(Tw)
    mug, wrist = np.stack(mug), np.stack(wrist)
    inputs = np.load(BASE / 'examples/r1_multicontact/runs/humannet-alignment-20261117/render/hot3d_ik_inputs.npz', allow_pickle=False)
    # pad_before 与官方手腕同处源（Aria world）系——直接比较，不做 fixture 变换
    pad_src = inputs['pad_before']
    d_wrist = np.linalg.norm(pad_src[:, :3, 3] - wrist[:, :3, 3], axis=1) * 1000
    mug_c = mug[:, :3, 3]
    mug_speed = np.linalg.norm(np.diff(mug_c, axis=0), axis=1) * 1000
    hand_to_mug = np.linalg.norm(wrist[:, :3, 3] - mug_c, axis=1) * 1000
    rows = [dict(frame=i, pad_wrist_diff_mm=float(d_wrist[i]), hand_to_mug_mm=float(hand_to_mug[i]),
                 mug_step_mm=float(mug_speed[i - 1]) if i else 0.) for i in frames]
    write_csv(out_dir / 'hot3d_frames.csv', rows)
    return dict(case='hot3d',
                pad_vs_official_wrist_p50_mm=float(np.median(d_wrist)),
                pad_vs_official_wrist_p95_mm=float(np.quantile(d_wrist, .95)),
                mug_moved=bool(mug_speed.max() > 20),
                mug_max_step_mm=float(mug_speed.max()),
                min_hand_to_mug_mm=float(hand_to_mug.min()),
                blocked_routes=['Aria 鱼眼投影模型未在本机实现 → 图像级回投未跑',
                                '无 pair 物体独立网格路由（pair T_world_object=官方杯位姿刚体变换，构造上恒等）'],
                contact_window_conclusion='150 帧内手腕与杯子最近 %.0fmm，未确认抓取接触窗；且无 AGILE 输入链 → 无可用接触窗' % hand_to_mug.min())


# ---------------------------------------------------------------------------
def main():
    out_dir = OUT / 'reproject'
    out_dir.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:] or None
    summary = []
    if only is None or '456' in only:
        frozen_pair = BASE / 'examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2/paired_targets.npz'
        old = BASE / 'examples/456483158-mobile-grasp/scene_agile/agile_ras_pair_final/aligned'
        summary.append(check_456(frozen_pair, old, 'frozen', out_dir))
        new_pair = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/pair-fix/456/pair-fixed/paired_targets.npz'
        for tag, al, pp in (('agile-fixed-v1', BASE / 'examples/r1_multicontact/runs/five-case-review/round2/pair-fix/456/agile-fixed/aligned', None),
                            ('agile-fixed-v2', BASE / 'examples/r1_multicontact/runs/five-case-review/round2/pair-fix/456/agile-fixed-v2/aligned', new_pair)):
            if al.exists():
                summary.append(check_456(pp if (pp and pp.exists()) else frozen_pair, al, tag, out_dir))
    if only is None or 'ep4' in only:
        summary.append(check_ep4(BASE / 'examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package/paired_targets.npz', 'frozen', out_dir))
        newp = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/pair-fix/ep4/pair-fixed/paired_targets.npz'
        if newp.exists():
            summary.append(check_ep4(newp, 'fixed', out_dir))
    if only is None or 'hoi4d' in only:
        summary.append(check_hoi4d(out_dir))
    if only is None or 'chairbottle' in only:
        summary.append(check_chairbottle(out_dir))
    if only is None or 'hot3d' in only:
        summary.append(check_hot3d(out_dir))
    text = json.dumps(summary, indent=1, ensure_ascii=False)
    print(text)
    (out_dir / 'summary.json').write_text(text + '\n')


if __name__ == '__main__':
    main()
