#!/usr/bin/env python3
"""456（耳机盒）逐级回投取证 — 只读取证，不修改任何生产产物。

对同一源帧把五路观测投回原片：
  A. 相机链自洽（K 缩放、pair R_c2w/t_c2w vs RAS 原始 w2c、AGILE 相机 vs RAS 相机）
  B. AGILE 相机系内部（原手回投：MANO 关节 vs 手掩码；物体回投：网格 vs 物体掩码；
     AGILE 内部指尖-网格距离）
  C. 世界系 W（pair 自带相机）：world_joints / 写入 pad / raw retarget pad /
     mesh@T_world_object / mesh@raw AGILE 锚点物体位姿 → 掩码距离
  D. 变换组合与工具偏置（T_W_G@T_G_O≈T_W_O、pad=gripper+PAD_FWD·x̂、
     svd_gripper_pose 复现）
  E. 关键帧叠加图

输出：anchor_checks.csv / window_checks.csv / overlay_F*.png / summary 数值。
"""
import csv as _csv
import cv2
import json
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial.transform import Rotation, Slerp

BASE = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/divergence-456'
PKG = BASE / 'examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2'
FROZEN_GEO = BASE / 'examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined/geometry.json'
AGILE = BASE / 'examples/456483158-mobile-grasp/scene_agile/agile_ras_pair_final/aligned'
RAS_NPZ = BASE / 'examples/456483158-mobile-grasp/scene_agile/ras_raw.npz'
MASK_DIR = Path('/cto_studio/linzhengan/mano_ws/AGILE/output/456483158/seq_ef3r/mask')
VIDEO = BASE / 'examples/456483158.mp4'

# ---- svd_gripper_pose 常量（照抄 examples/egoexplore/ep5/hoi-source-map.9cR4ka/cb_svd_retarget.py:35-45）----
FINGER_BASE_DIST = 0.026906
GRIP_MAX = 0.05
W_Y = 5.0
PAD_FWD = 0.0369  # scripts/robotwin_r1_duck_grasp.py:68 gripper_link -> pad 中心, 沿局部 +x


def svd_gripper_pose(wrist, f1, f2, prefix='right'):
    v_finger = f2 - f1
    finger_dist = float(np.linalg.norm(v_finger))
    jv = max(0.0, min(GRIP_MAX, (finger_dist - FINGER_BASE_DIST) / 2))
    finger_mid = (f1 + f2) / 2
    pointing = finger_mid - wrist
    pointing = pointing / max(np.linalg.norm(pointing), 1e-6)
    y_sign = 1.0 if prefix == 'right' else -1.0
    opening = y_sign * v_finger / max(finger_dist, 1e-6)
    gx = np.array([1.0, 0.0, 0.0]); gy = np.array([0.0, 1.0, 0.0])
    W = np.diag([1.0, W_Y])
    A = np.column_stack([gx, gy]) @ W
    B = np.column_stack([pointing, opening]) @ W
    H = A @ B.T
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    root_R = Vt.T @ np.diag([1.0, 1.0, np.sign(d)]) @ U.T
    o1 = np.array([0.0, -FINGER_BASE_DIST / 2, 0.0])
    o2 = np.array([0.0, +FINGER_BASE_DIST / 2, 0.0])
    f1_in = o1 + o1 * 0 + np.array([0.0, 1.0, 0.0]) * jv * 0  # 占位
    f1_in = o1 + np.array([0.0, 1.0, 0.0]) * jv
    f2_in = o2 + np.array([0.0, 1.0, 0.0]) * jv
    mid_in = (f1_in + f2_in) / 2
    root_pos = finger_mid - root_R @ mid_in
    return root_pos, root_R, jv


def project(K, R_c2w, t_c2w, X):
    """X (N,3) 世界系 -> 像素 (N,2) 与相机 z。

    paired_targets.npz 约定（build_paired_scene.py:262-263）：R_c2w 存 cam→world
    旋转 R_wc（c2w），t_c2w 存相机中心 C_wc。故 p_cam = (X − C) @ R_wc（行向量形式）。
    """
    Xc = (X - t_c2w[None, :]) @ R_c2w
    z = Xc[:, 2]
    uv = (K @ Xc.T).T
    return uv[:, :2] / z[:, None], z


def mask_dist_field(mask_bool):
    """扩边画布上的距离场：出画像素也能得到到掩码的真实距离（不 clip）。

    cv2.distanceTransform 计算"非零像素→最近零像素"的距离，故画布须在
    掩码处置 0、其余（含 padding）置 1；否则 padding 全 0 会让出画点误报 0px。
    """
    h, w = mask_bool.shape
    M = 1280  # 边缘余量
    canvas = np.ones((h + 2 * M, w + 2 * M), dtype=np.uint8)
    canvas[M:M + h, M:M + w][mask_bool] = 0
    field = cv2.distanceTransform(canvas, cv2.DIST_L2, 3)
    return field, M


def px_dist(fieldM, uv):
    """fieldM: (field, margin)。返回每点到掩码的像素距离；不越界限制。"""
    field, M = fieldM
    x = np.round(uv[:, 0]).astype(int) + M
    y = np.round(uv[:, 1]).astype(int) + M
    x = np.clip(x, 0, field.shape[1] - 1)
    y = np.clip(y, 0, field.shape[0] - 1)
    return field[y, x]


def in_frame(uv, w=720, h=1280, margin=0):
    return (uv[:, 0] >= -margin) & (uv[:, 0] < w + margin) & (uv[:, 1] >= -margin) & (uv[:, 1] < h + margin)


def old_mask_dist_field(mask_bool):
    return cv2.distanceTransform((~mask_bool).astype(np.uint8), cv2.DIST_L2, 3)


def vertex_min_dist_to_mesh(V_target, mesh_V):
    """逐顶点最近距离（对 ~2 万顶点网格，比精确三角形距离偏大 <1mm）。"""
    d = np.linalg.norm(mesh_V[:, None, :] - V_target[None], axis=2)
    return d.min(1)


def main():
    log = []
    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    # ================= 数据加载 =================
    P = np.load(PKG / 'paired_targets.npz')
    fr = P['src_frames']
    geo = json.loads(FROZEN_GEO.read_text())
    K = np.load(AGILE / 'camera_data.npz')['intrinsic'].astype(float)
    agile_ids = np.load(AGILE / 'camera_data.npz')['prediction_frame_ids'].astype(int)
    agile_cam = np.load(AGILE / 'camera_data.npz')['cam_c2w'].astype(float)
    T_co = np.load(AGILE / 'object_poses.npz')['object_poses_in_cam'].astype(float)
    obj_scale = float(np.load(AGILE / 'object_poses.npz')['object_scale'].ravel()[0])
    jcam = np.load(AGILE / 'optimized_mano_joints.npz')['mano_joints'][:, 0].astype(float)
    anchors = agile_ids * 3
    pair_scale = geo['agile_camera_scale']
    mesh_scale = geo['mesh_scale']

    case = trimesh.load(PKG / 'scene_assets/case_metric.obj', force='mesh', process=False)
    agile_mesh = trimesh.load(AGILE / 'object_mesh.obj', force='mesh', process=False)
    V_metric = case.vertices  # 已烘焙 mesh_scale 的米制网格
    V_agile = agile_mesh.vertices * obj_scale  # AGILE 相机系渲染尺度

    ras = np.load(RAS_NPZ)
    mapf = ras['source_frames'].astype(int)
    w2c = ras['w2c'].astype(float)
    camR = np.transpose(w2c[:, :3, :3], (0, 2, 1))
    camC = -np.einsum('fij,fj->fi', camR, w2c[:, :3, 3])
    s = geo['scene_scale']; wR = np.array(geo['scene_rotation']); off = np.array(geo['scene_translation'])
    R_wc_map = wR @ camR
    C_wc_map = s * (camC @ wR.T) + off

    mask_npz = np.load(PKG / 'source_right_hand_masks_10hz.npz')
    mframes = mask_npz['source_frames'].astype(int)
    masks = mask_npz['masks'].astype(bool)

    cap = cv2.VideoCapture(str(VIDEO))
    ok, f0 = cap.read()
    say(f'# 视频: {VIDEO}  首帧 shape={None if not ok else f0.shape}  K(AGILE)={K.ravel().round(2)}')
    say(f'# AGILE 锚点源帧: {anchors.tolist()}')
    say(f'# pair_scale={pair_scale:.6f} mesh_scale={mesh_scale:.6f} object_scale(AGILE)={obj_scale:.6f}')
    say(f'# 网格顶点: metric={len(V_metric)} agile={len(agile_mesh.vertices)}  extent_mm={1000*case.extents.round(2).tolist()}')

    # ================= A. 相机链自洽 =================
    say('\n== A. 相机链 ==')
    # A1 K 缩放
    K_ras = ras['K_mean'].astype(float)
    sx, sy = 720 / 384, 1280 / 688
    K_scaled = np.diag([K_ras[0, 0] * sx, K_ras[1, 1] * sy, 1.0]).astype(float)
    K_scaled[0, 2], K_scaled[1, 2] = K_ras[0, 2] * sx, K_ras[1, 2] * sy
    say(f'A1 K_agile vs K_ras*({sx:.4f},{sy:.4f}): fx {K[0,0]:.2f}/{K_scaled[0,0]:.2f} fy {K[1,1]:.2f}/{K_scaled[1,1]:.2f} cx {K[0,2]:.1f}/{K_scaled[0,2]:.1f} cy {K[1,2]:.1f}/{K_scaled[1,2]:.1f}  最大差 {np.abs(K-K_scaled).max():.3f}px')
    # A2 pair 相机 vs RAS->W 相机（在 32 个建图帧上；t_c2w=相机中心）
    idx = np.searchsorted(fr, mapf)
    ang = (Rotation.from_matrix(P['R_c2w'][idx].transpose(0, 2, 1) @ R_wc_map)).magnitude() * 180 / np.pi
    td = np.linalg.norm(P['t_c2w'][idx] - C_wc_map, axis=1) * 1000
    say(f'A2 pair.R_c2w vs wR@ras_camR: 角差 p50/p95/max={np.median(ang):.4f}/{np.quantile(ang,.95):.4f}/{ang.max():.4f}°   中心差 p50/p95/max={np.median(td):.3f}/{np.quantile(td,.95):.3f}/{td.max():.3f} mm')
    # A3 AGILE 相机 vs RAS 相机（旋转；两世界各自定义，仅记录，不作为同相机判据）
    mi = np.searchsorted(mapf, anchors)
    assert np.array_equal(mapf[mi], anchors), 'AGILE 锚点必须是 RAS 建图帧'
    ang3 = (Rotation.from_matrix(agile_cam[:, :3, :3].transpose(0, 2, 1) @ R_wc_map[mi])).magnitude() * 180 / np.pi
    say(f'A3 AGILE.cam_c2w 旋转 vs RAS→W camR: 角差 p50/p95/max={np.median(ang3):.3f}/{np.quantile(ang3,.95):.3f}/{ang3.max():.3f}°（两世界各自 c2w，仅记录；判据以 B/C 回投为准）')

    # ================= D. 组合/偏置（先做，供锚点表引用） =================
    say('\n== D. 变换组合与工具偏置 ==')
    comp = np.abs(P['T_world_gripper'] @ P['T_gripper_object'] - P['T_world_object'])
    say(f'D1 T_W_G@T_G_O vs T_W_O: max|Δ|={comp.max():.2e}（平移分量 {comp[:,:3,3].max()*1000:.4f} mm）')
    pad_offset = P['T_world_pad_retarget'][:, :3, 3] - P['T_world_gripper'][:, :3, 3]
    expect = PAD_FWD * P['T_world_gripper'][:, :3, 0]
    off_err = np.linalg.norm(pad_offset - expect, axis=1) * 1000
    rot_err = (Rotation.from_matrix(P['T_world_pad_retarget'][:, :3, :3].transpose(0, 2, 1) @ P['T_world_gripper'][:, :3, :3])).magnitude() * 180 / np.pi
    say(f'D2 T_world_pad_retarget = T_world_gripper + {PAD_FWD}·x̂: 偏差 p50/max={np.median(off_err):.4f}/{off_err.max():.4f} mm, 旋转差 p50/max={np.median(rot_err):.6f}/{rot_err.max():.6f}°')
    # D3 svd 复现
    wj = P['world_joints']
    gp = np.empty((300, 3)); gr = np.empty((300, 3, 3)); gjv = np.empty(300)
    for f in range(300):
        gp[f], gr[f], gjv[f] = svd_gripper_pose(wj[f, 0], wj[f, 4], wj[f, 8], 'right')
    pos_err = np.linalg.norm(gp - P['T_world_gripper'][:, :3, 3], axis=1) * 1000
    rot_e = (Rotation.from_matrix(gr.transpose(0, 2, 1) @ P['T_world_gripper'][:, :3, :3])).magnitude() * 180 / np.pi
    say(f'D3 svd_gripper_pose(world_joints) 复现 T_world_gripper: 位置差 p50/p95/max={np.median(pos_err):.4f}/{np.quantile(pos_err,.95):.4f}/{pos_err.max():.4f} mm, 角差 p95={np.quantile(rot_e,.95):.4f}°')
    grip_d = np.linalg.norm(P['grip'] - P['grip_retarget'], axis=1) * 1000
    say(f'D4 grip vs grip_retarget: p50/p95/max={np.median(grip_d):.2f}/{np.quantile(grip_d,.95):.2f}/{grip_d.max():.2f} mm')

    # ================= 原始 AGILE 物体锚点（重建 build_paired_scene.py:130-140 的 W 位姿） =================
    obj_R_cam = T_co[:, :3, :3]
    obj_p_cam = T_co[:, :3, 3]
    raw_anchor_R = R_wc_map[mi] @ obj_R_cam
    raw_anchor_p = C_wc_map[mi] + pair_scale * np.einsum('fij,fj->fi', R_wc_map[mi], obj_p_cam)

    # ================= B2b. RAS 深度对拍（沿射线深度，独立于 2D 掩码） =================
    # 锚点帧都是 RAS 建图帧；pair 相机 == RAS 相机（A2 已证 0 差）。
    # W 系米制深度 = scene_scale × RAS 深度（相似变换只乘尺度）。
    ras_depth = ras['depth'].astype(float)  # (32, 688, 384) RAS 尺度
    ras_H, ras_W = ras_depth.shape[1:]
    def ras_depth_at(map_idx, uv_norm):
        """uv_norm: (N,2) 像素（720x1280 全分辨率）→ RAS 深度（双线性，越界 NaN）。"""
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

    say('\n== B2b. RAS 深度对拍（锚点帧；正值=AGILE 点比场景深度更近） ==')
    say('frame, 物体质心 AGILE 深度mm vs RAS深度mm(差), 拇指尖 AGILE vs RAS(差), 食指尖 AGILE vs RAS(差), 腕 AGILE vs RAS(差)')
    depth_rows = []
    for i, f in enumerate(anchors):
        drow = ras_depth[mi[i]]
        # AGILE 相机系点 → 像素；深度（AGILE 米）× pair_scale → W 米
        def ag_z_px(pts):
            z = pts[:, 2]
            uv = (K @ pts.T).T
            uv = uv[:, :2] / z[:, None]
            return z * pair_scale * 1000, uv
        zc_obj, uv_obj = ag_z_px(np.stack([T_co[i, :3, 3]]))
        z_obj = zc_obj[0]; uv_obj = uv_obj[0]
        zj, uvj2 = ag_z_px(jcam[i])
        zsel = [0, 4, 8]
        dr_obj = ras_depth_at(mi[i], uv_obj[None])[0]
        dr_j = ras_depth_at(mi[i], uvj2)
        row = dict(frame=int(f),
                   obj_z_agile_mm=z_obj, obj_z_ras_mm=dr_obj * s * 1000,
                   thumb_z_agile_mm=zj[4], thumb_z_ras_mm=dr_j[4] * s * 1000,
                   index_z_agile_mm=zj[8], index_z_ras_mm=dr_j[8] * s * 1000,
                   wrist_z_agile_mm=zj[0], wrist_z_ras_mm=dr_j[0] * s * 1000)
        depth_rows.append(row)
        fmt = lambda a, b: 'NaN' if not np.isfinite(b) else f'{a:.0f}/{b:.0f}({a-b:+.0f})'
        say(f'F{f:3d} 物体 {fmt(z_obj, row["obj_z_ras_mm"])}  拇j4 {fmt(zj[4], row["thumb_z_ras_mm"])}  食j8 {fmt(zj[8], row["index_z_ras_mm"])}  腕j0 {fmt(zj[0], row["wrist_z_ras_mm"])}')
    with (OUT / 'depth_checks.csv').open('w', newline='') as fh:
        wtr = _csv.DictWriter(fh, fieldnames=list(depth_rows[0].keys()))
        wtr.writeheader(); wtr.writerows(depth_rows)

    # ================= B/C. 回投与掩码比对 =================
    cap = cv2.VideoCapture(str(VIDEO))
    rows_anchor = []
    rows_window = []
    overlay_frames = [60, 64, 70, 75, 82, 90, 124, 150, 220, 240]

    say('\n== B. AGILE 相机系内部（锚点帧，无 W 变换） ==')
    say('frame, 关节→手掩码 px 距离(腕/拇/食), 指尖-网格 mm(相机系, 精确), 物体网格顶点落入物体掩码比例, 物体质心→掩码 px, AGILE/RAS 相机角差°')

    def agile_object_mask(f):
        p = MASK_DIR / 'object' / f'{f//3:05d}.png'
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        return (cv2.resize(m, (720, 1280), interpolation=cv2.INTER_NEAREST) > 0) if m is not None else None

    def agile_hand_mask(f):
        p = MASK_DIR / 'hand' / f'{f//3:05d}.png'
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        return (cv2.resize(m, (720, 1280), interpolation=cv2.INTER_NEAREST) > 0) if m is not None else None

    for i, f in enumerate(anchors):
        hm = agile_hand_mask(f)
        om = agile_object_mask(f)
        hmf = mask_dist_field(hm)
        uv_j, z_j = project(K, np.eye(3), np.zeros(3), jcam[i])  # 相机系直接投
        jsel = [0, 4, 8]
        jdist = px_dist(hmf, uv_j)[jsel]
        # AGILE 物体网格顶点 → 像素
        Vc = V_agile @ T_co[i, :3, :3].T + T_co[i, :3, 3]
        uv_o, z_o = project(K, np.eye(3), np.zeros(3), Vc)
        omf = mask_dist_field(om)
        inside = om[np.clip(np.round(uv_o[:, 1]).astype(int), 0, 1279), np.clip(np.round(uv_o[:, 0]).astype(int), 0, 719)]
        cen = T_co[i, :3, 3]
        uv_c, _ = project(K, np.eye(3), np.zeros(3), cen[None])
        cdist = px_dist(omf, uv_c)[0]
        # AGILE 内部指尖-网格（精确三角形采样近似: 顶点距离下界）
        tips = jcam[i, [4, 8]]
        tip_mm = vertex_min_dist_to_mesh(tips, Vc) * 1000
        rows_anchor.append(dict(frame=int(f),
            j2d_wrist_px=jdist[0], j2d_thumb_px=jdist[1], j2d_index_px=jdist[2],
            wrist_in_frame=bool(in_frame(uv_j)[0]), thumb_in_frame=bool(in_frame(uv_j)[4]),
            index_in_frame=bool(in_frame(uv_j)[8]),
            z_wrist=z_j[0], z_thumb=z_j[1], z_index=z_j[2],
            agile_tip_mesh_mm_thumb=tip_mm[0], agile_tip_mesh_mm_index=tip_mm[1],
            obj_vert_inside_frac=float(inside.mean()), obj_centroid_to_mask_px=cdist,
            cam_rot_diff_deg=ang3[i]))
        fin = in_frame(uv_j)[jsel]
        say(f'F{f:3d} 手px[{jdist[0]:.0f},{jdist[1]:.0f},{jdist[2]:.0f}]{"!" if not fin.all() else ""} 内距mm[{tip_mm[0]:.0f},{tip_mm[1]:.0f}] 物体面{inside.mean():.2f} 质心px{cdist:.0f} 相机差{ang3[i]:.2f}°')

    # ================= C. 世界系 W 回投（全 10Hz 帧） =================
    say('\n== C. 世界系 W（pair 自带相机 R_c2w/t_c2w + K） vs 10Hz 掩码 ==')
    say('frame, world_joints 手px(腕/拇/食), 写入pad 手px, retarget pad 手px, mesh@T_W_O 物体面比例/质心px, mesh@raw锚点 物体面比例(锚点帧), tips→mesh mm(W)')

    def hand_mask_at(f):
        k = np.searchsorted(mframes, f, side='right') - 1
        return masks[k] if k >= 0 and mframes[k] == f else None

    vmd = np.load(OUT / 'distances_w.npz')  # 已算的 W 系指尖/pad-网格距离（顶点近似）
    anchors_set = set(anchors.tolist())
    frames_10 = mframes[mframes <= 297]
    cap = cv2.VideoCapture(str(VIDEO))
    overlays = {}
    for f in frames_10:
        hm = masks[np.searchsorted(mframes, f)]
        om = agile_object_mask(f)
        hmf = mask_dist_field(hm)
        uvj, zj = project(K, P['R_c2w'][f], P['t_c2w'][f], wj[f, [0, 4, 8]])
        jd = px_dist(hmf, uvj)
        uvp, _ = project(K, P['R_c2w'][f], P['t_c2w'][f], P['T_world_pad'][f, :3, 3][None])
        pd_ = px_dist(hmf, uvp)[0]
        uvpr, _ = project(K, P['R_c2w'][f], P['t_c2w'][f], P['T_world_pad_retarget'][f, :3, 3][None])
        pdr = px_dist(hmf, uvpr)[0]
        R, p = P['T_world_object'][f, :3, :3], P['T_world_object'][f, :3, 3]
        Wv = V_metric @ R.T + p
        uvo, zo = project(K, P['R_c2w'][f], P['t_c2w'][f], Wv)
        inside = om[np.clip(np.round(uvo[:, 1]).astype(int), 0, 1279), np.clip(np.round(uvo[:, 0]).astype(int), 0, 719)]
        cen_uv, _ = project(K, P['R_c2w'][f], P['t_c2w'][f], p[None])
        omf = mask_dist_field(om)
        cen_px = px_dist(omf, cen_uv)[0]
        raw_frac = np.nan
        raw_bottom_m = np.nan
        if f in anchors_set:
            ai = int(np.flatnonzero(anchors == f)[0])
            raw_bottom_m = float(np.min(V_metric @ raw_anchor_R[ai][2]) + raw_anchor_p[ai][2])
            Wvr = V_metric @ raw_anchor_R[ai].T + raw_anchor_p[ai]
            uvor, _ = project(K, P['R_c2w'][f], P['t_c2w'][f], Wvr)
            raw_frac = float(om[np.clip(np.round(uvor[:, 1]).astype(int), 0, 1279), np.clip(np.round(uvor[:, 0]).astype(int), 0, 719)].mean())
        rows_window.append(dict(frame=int(f), j2d_wrist_px=jd[0], j2d_thumb_px=jd[1], j2d_index_px=jd[2],
            joints_in_frame=bool(in_frame(uvj).all()), pad_in_frame=bool(in_frame(uvp)[0]),
            padret_in_frame=bool(in_frame(uvpr)[0]),
            pad_to_hand_px=pd_, padret_to_hand_px=pdr,
            obj_vert_inside_frac=float(inside.mean()), obj_centroid_to_mask_px=cen_px,
            raw_anchor_obj_vert_inside_frac=raw_frac, raw_anchor_obj_bottom_m=raw_bottom_m,
            tips_to_mesh_W_mm=vmd['tips'][f].max() * 1000 if f in anchors_set else np.nan,
            z_obj_centroid=zo.mean()))
        if f in overlay_frames:
            ok2, img = cap.read() if False else (True, None)
            overlays[f] = dict(hm=hm.copy(), om=None if om is None else om.copy(),
                               uvj=uvj.copy(), uvp=uvp.copy(), uvpr=uvpr.copy(), uvo=uvo.copy(),
                               inside=inside, cen_uv=cen_uv.copy())
    cap.release()

    # 覆盖原始 AGILE 关节投影（锚点帧）到 overlays
    for i, f in enumerate(anchors):
        if f in overlays:
            uva, _ = project(K, np.eye(3), np.zeros(3), jcam[i])
            overlays[f]['uva'] = uva.copy()
            overlays[f]['uv_agile_obj'], _ = project(K, np.eye(3), np.zeros(3),
                V_agile @ T_co[i, :3, :3].T + T_co[i, :3, 3])

    # ================= E. 叠加图 =================
    cap = cv2.VideoCapture(str(VIDEO))
    want = sorted(overlays)
    got = {}
    fi = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if fi in want:
            got[fi] = img.copy()
        fi += 1
    cap.release()
    for f in want:
        img = got[f].copy()
        ov = overlays[f]
        def draw(uv, color, r=4):
            uv = np.asarray(uv)
            for x, y in uv[np.isfinite(uv).all(1)]:
                if 0 <= y < 1280 and 0 <= x < 720:
                    cv2.circle(img, (int(round(x)), int(round(y))), r, color, -1)
        draw(ov['uvo'], (255, 120, 0), 1)          # mesh@T_W_O 蓝橙点云轮廓
        if 'uv_agile_obj' in ov:
            draw(ov['uv_agile_obj'], (0, 200, 255), 1)  # AGILE 相机系物体网格 黄
        if 'uva' in ov:
            draw(ov['uva'], (0, 0, 255), 5)        # AGILE 相机系 MANO 关节 红
        draw(ov['uvj'], (0, 80, 255), 4)           # W 系 world_joints 橙红
        draw(ov['uvp'], (0, 255, 0), 6)            # 写入 pad 绿
        draw(ov['uvpr'], (255, 0, 255), 6)         # raw retarget pad 品红
        cv2.circle(img, (int(ov['cen_uv'][0, 0]), int(ov['cen_uv'][0, 1])), 8, (255, 255, 0), 2)
        cv2.putText(img, f'F{f}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        small = cv2.resize(img, (540, 960))
        cv2.imwrite(str(OUT / f'overlay_F{f:03d}.png'), small)

    # ================= CSV 落盘 =================
    with (OUT / 'anchor_checks.csv').open('w', newline='') as fh:
        wtr = _csv.DictWriter(fh, fieldnames=list(rows_anchor[0].keys()))
        wtr.writeheader(); wtr.writerows(rows_anchor)
    with (OUT / 'window_checks.csv').open('w', newline='') as fh:
        wtr = _csv.DictWriter(fh, fieldnames=list(rows_window[0].keys()))
        wtr.writeheader(); wtr.writerows(rows_window)

    # ================= 汇总统计 =================
    ra = {k: np.array([r[k] for r in rows_anchor]) for k in rows_anchor[0]}
    rw = {k: np.array([r[k] for r in rows_window]) for k in rows_window[0]}
    g = lambda a: slice(None)
    say('\n== 汇总（20 锚点 / 100 个 10Hz 帧） ==')
    for k in ['j2d_wrist_px', 'j2d_thumb_px', 'j2d_index_px', 'obj_vert_inside_frac', 'obj_centroid_to_mask_px', 'cam_rot_diff_deg']:
        v = ra[k]
        say(f'锚点 {k}: p50={np.median(v):.2f} p95={np.quantile(v,.95):.2f} max={v.max():.2f}')
    for k in ['j2d_wrist_px', 'j2d_thumb_px', 'j2d_index_px', 'pad_to_hand_px', 'padret_to_hand_px',
              'obj_vert_inside_frac', 'obj_centroid_to_mask_px']:
        v = rw[k]
        say(f'W10Hz {k}: p50={np.median(v):.2f} p95={np.quantile(v,.95):.2f} max={v.max():.2f}')
    # 抓取窗 F60-95 与历史检查窗 F64-90 分段
    wsel = np.array([r['frame'] for r in rows_window])
    for lo, hi, name in [(60, 95, 'grasp win F60-95'), (64, 90, 'check win F64-90'), (150, 230, 'carry late'), (230, 297, 'release')]:
        m = (wsel >= lo) & (wsel <= hi)
        say(f'[{name}] j2d_thumb p50={np.median(rw["j2d_thumb_px"][m]):.0f}px pad→hand p50={np.median(rw["pad_to_hand_px"][m]):.0f}px padret→hand p50={np.median(rw["padret_to_hand_px"][m]):.0f}px obj_inside p50={np.median(rw["obj_vert_inside_frac"][m]):.2f} obj_centroid_px p50={np.median(rw["obj_centroid_to_mask_px"][m]):.0f}')
    # raw AGILE 锚点物体在 W 的离地高度（vs 编辑后 pair 的桌面吸附 0.5mm）
    ra_frames = np.array([r['frame'] for r in rows_window])
    m = np.isfinite(rw['raw_anchor_obj_bottom_m'])
    if m.any():
        table_z = geo['supports']['table']['center'][2]
        chair_z = geo['supports']['chair']['center'][2]
        bottoms = rw['raw_anchor_obj_bottom_m'][m]; frs = ra_frames[m]
        say('raw AGILE 锚点物体底面高度（W，米）: ' + ', '.join(f'F{int(a)}={b:.3f}(vs桌{table_z:.3f} {1000*(b-table_z):+.0f}mm)' for a, b in zip(frs, bottoms)))

    (OUT / 'forensic_log.txt').write_text('\n'.join(log) + '\n')
    say(f'\n输出目录: {OUT}')


if __name__ == '__main__':
    main()
