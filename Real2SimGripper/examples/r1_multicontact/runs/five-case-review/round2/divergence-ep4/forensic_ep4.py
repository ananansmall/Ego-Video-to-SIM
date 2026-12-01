#!/usr/bin/env python3
"""ep4（小烧瓶，file-003.mp4 F531–F840）逐级回投取证 — 只读取证。

层级（对应 456 同名判据）：
  原手   = tracking/source_right_wrist_ras_metric.npz 的 world_joints/T_world_pad_retarget
           （EF3R 度量手 → RAS 朝向米制系；散点帧 518–850，304 valid）
  Stage0 = /tmp/ep4entry/stage0/stage0_trace.npz（已拷贝 preservation；field_map: pad←pair pad）
  写入pair = wbc-20261117/ep4_pose10_confirm/package/paired_targets.npz（531–840 连续）
检查：
  A. 身份/帧对齐（源帧偏移一致性）
  B. 三层 pad 分离（逐帧差 + 分段）+ pair 构造复算（interp+savgol/程序化段）
  C. 腕→指垫工具偏置一致性
  D. 回投：腕 j0/j4/j8 + 双路 pad + mesh@T_world_object vs 烧瓶掩码；深度对拍（RAS depth png）
  E. 关键帧叠加图
"""
import csv as _csv
import cv2
import json
import numpy as np
import trimesh
from pathlib import Path
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

BASE = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/divergence-ep4'
RUN = BASE / 'examples/egoexplore/ep4/runs/source-small-flask-20261117'
PKG = BASE / 'examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package'
ST0 = OUT / 'preserved_stage0_tmp' / 'stage0_trace.npz'
VIDEO = BASE / 'examples/file-003.mp4'
QC = RUN / 'source_frames/F531-840_sam3_720x368'
PAD_FWD = 0.0369  # scripts/robotwin_r1_duck_grasp.py:68（rg.PAD_FWD）

RAS = BASE / 'examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954-stage3-recovery/ras'
RAS_KF_FRAMES = np.array([0, 77, 155, 233, 310, 388, 466, 543, 621, 699, 777, 854])


RUPM = 0.5894632847209771  # ras_units_per_meter: 0.5895 RAS 单位 = 1 米（metres = units/RUPM）


def project(K, R_c2w, t_c2w, X):
    """X 为米制世界系 → 先乘 RUPM 变 RAS 单位，再按 w2c 投影：Xc = R@X + t。"""
    Xr = np.asarray(X, float) * RUPM
    Xc = Xr @ R_c2w.T + t_c2w
    z = Xc[:, 2]
    uv = (K @ Xc.T).T
    return uv[:, :2] / z[:, None], z


def mask_dist_field(mask_bool):
    """cv2.distanceTransform 取"非零像素→最近零像素"距离：掩码处 0、其余（含
    padding）置 1，否则 padding 全 0 会让出画点误报 0px。"""
    h, w = mask_bool.shape
    M = 800
    canvas = np.ones((h + 2 * M, w + 2 * M), dtype=np.uint8)
    canvas[M:M + h, M:M + w][mask_bool] = 0
    return cv2.distanceTransform(canvas, cv2.DIST_L2, 3), M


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


def in_frame(uv, w=720, h=368):
    uv = np.asarray(uv, float)
    return np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)


def main():
    log = []
    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    T = np.load(RUN / 'tracking/source_right_wrist_ras_metric.npz')
    C = np.load(RUN / 'camera/dense/camera_poses_ras.npz')
    P = np.load(PKG / 'paired_targets.npz')
    S = np.load(ST0)
    M = np.load(RUN / 'masks/sam3_tracker_point_track/small_flask_point_track.npz')
    K = C['intrinsic'].astype(float)
    w2c = C['w2c'].astype(float)
    fr_t = T['source_frames'].astype(int)     # 散点 518..850
    fr_p = P['src_frames'].astype(int)        # 连续 531..840
    frame = M['source_frame'].astype(int)     # 烧瓶轨迹帧（=fr_p）
    manifest = json.loads((RUN / 'r1_parent/source_pair/source_pair_manifest.json').read_text())
    pick_anchor = manifest['pick_source_anchor']      # 545
    release = manifest['independently_observed_release_source_frame']  # 825

    say('# A. 身份与帧对齐')
    say(f"A0 视频帧数 3109, 窗口 531-840; tracking 帧散点 {fr_t[0]}..{fr_t[-1]} n={len(fr_t)} 间隔 uniq={sorted(set(np.diff(fr_t).tolist()))}")
    say(f"A0 package/Stage0 帧 {fr_p[0]}..{fr_p[-1]} n={len(fr_p)} 连续={np.array_equal(np.diff(fr_p), np.ones(len(fr_p)-1, dtype=fr_p.dtype))}")
    say(f"A0 烧瓶轨迹帧==package 帧: {np.array_equal(frame, fr_p)}; camera 帧==tracking 帧: {np.array_equal(C['source_frames'], fr_t)}")
    say(f"A0 pick_anchor=F{pick_anchor} release=F{release} (source_pair_manifest)")
    valid = T['valid']; filled = T['filled']
    obs = P['source_wrist_observed']
    say(f"A0 tracking valid={valid.sum()} filled={filled.sum()} valid&~filled={(valid&~filled).sum()}; package observed={obs.sum()}; Stage0 hand_observed={S['hand_observed'].sum()}")
    obs_frames = fr_p[obs]
    say(f"A0 observed 帧范围 F{obs_frames.min()}..F{obs_frames.max()}")
    i_of = {f: i for i, f in enumerate(fr_t)}
    nan_rows = np.flatnonzero(np.isnan(T['T_world_pad_retarget']).any(axis=(1, 2)))
    say(f"A0 tracking retarget NaN 行: {[int(fr_t[i]) for i in nan_rows]} (valid={valid[nan_rows].tolist()})")
    # QC 帧映射验证：000000.jpg == 视频 F531（缩放后）
    cap = cv2.VideoCapture(str(VIDEO)); cap.set(cv2.CAP_PROP_POS_FRAMES, 531)
    ok, vf = cap.read(); cap.release()
    qf = cv2.imread(str(QC / '000000.jpg'))
    vs = cv2.resize(vf, (720, 368), interpolation=cv2.INTER_AREA)
    mad = np.abs(vs.astype(float) - qf.astype(float)).mean()
    say(f"A0 QC/000000.jpg vs 视频 F531 缩放帧: mean|Δ|={mad:.2f} (0≈同帧同缩放)")

    say('\n# B. 三层 pad 分离')
    d_sp = np.abs(S['T_world_pad'].astype(float) - P['T_world_pad'].astype(float)).max()
    say(f"B1 Stage0.T_world_pad vs pair.T_world_pad: max|Δ|={d_sp:.3e}（field_map 直映射 → Stage0 ≡ 写入 pair）")
    # 在观测帧上 pair pad vs 原手 retarget pad
    rows = []
    for i, f in enumerate(fr_p):
        j = i_of.get(f)
        if j is None or not obs[i]:
            continue
        dp = np.linalg.norm(P['T_world_pad'][i, :3, 3] - T['T_world_pad_retarget'][j, :3, 3]) * 1000
        da = (Rotation.from_matrix(P['T_world_pad'][i, :3, :3].T @ T['T_world_pad_retarget'][j, :3, :3])).magnitude() * 180 / np.pi
        filled_row = bool(filled[j])
        seg = ('prepick' if f < pick_anchor else 'pick_blend' if f <= pick_anchor + 5 else
               'carry' if f < release - 21 else 'release_blend' if f <= release + 3 else 'withdraw')
        rows.append(dict(frame=int(f), seg=seg, filled=filled_row,
                         pad_diff_mm=dp, pad_rot_diff_deg=da))
    d = np.array([r['pad_diff_mm'] for r in rows])
    a = np.array([r['pad_rot_diff_deg'] for r in rows])
    say(f"B2 pair.pad vs 原手 retarget.pad（{len(rows)} 个观测帧）: p50={np.median(d):.1f} p95={np.quantile(d,.95):.1f} max={d.max():.1f}mm  角差 p50={np.median(a):.1f} p95={np.quantile(a,.95):.1f} max={a.max():.1f}°")
    segs = {}
    for r in rows:
        segs.setdefault(r['seg'], []).append(r['pad_diff_mm'])
    for k in ['prepick', 'pick_blend', 'carry', 'release_blend', 'withdraw']:
        if k in segs:
            v = np.array(segs[k])
            say(f"   [{k}] n={len(v)} p50={np.median(v):.1f} p95={np.quantile(v,.95):.1f} max={v.max():.1f} mm")
    first_gt10 = next((r['frame'] for r in rows if r['pad_diff_mm'] > 10), None)
    say(f"B2 首个 pad 差 >10mm 的观测帧: F{first_gt10}")
    # pair 构造复算：interp+savgol+Slerp（build_source_pair.py:9-13）
    ids = fr_t[valid & ~np.isnan(T['T_world_pad_retarget'].any(axis=(1, 2)))]
    known = T['T_world_pad_retarget'][valid & ~np.isnan(T['T_world_pad_retarget']).any(axis=(1, 2))]
    raw_p = np.column_stack([np.interp(frame, ids, known[:, k, 3]) for k in range(3)])
    raw_p = savgol_filter(raw_p, 11, 2, axis=0)
    interp = Rotation.from_matrix(known[:, :3, :3])
    raw_R = Slerp(ids, interp)(np.clip(frame, ids[0], ids[-1]))
    # 中段（carry）pair pad 应由 hold0 锚 + raw 相对轨迹构成；此处直接验证 pair pad 与
    # 平滑 retarget 采样之差（消除锚定平移后）
    carry = np.array([r['frame'] for r in rows if r['seg'] == 'carry'])
    sel = np.searchsorted(fr_p, carry)
    sm = raw_p[sel]
    # 去掉常数锚（pair pad − hold0 ≈ raw_p − raw_p[pick]）→ 比较（pair − raw_p平滑）逐帧差
    pk = int(np.searchsorted(fr_p, pick_anchor))
    diff_anchor = (P['T_world_pad'][sel, :3, 3] - sm) - (P['T_world_pad'][pk, :3, 3] - sm[pk])
    dd = np.linalg.norm(diff_anchor, axis=1) * 1000
    say(f"B3 carry 段 pair.pad 与平滑 retarget 采样差（去常数锚后）: p50={np.median(dd):.1f} p95={np.quantile(dd,.95):.1f} max={dd.max():.1f} mm（常数≠0 ⇒ pair=平滑retarget+固定锚）")
    placed = np.load(RUN / 'asset/registered/placed_asset.npz')
    init = placed['T_world_flask']; units2 = float(placed['ras_units_per_meter'])
    mesh_ = trimesh.load(RUN / 'asset/registered/small_flask_textured_metric.glb', force='mesh', process=False)
    neck = 0.77 * float(mesh_.bounds[1, 2])
    hold0 = init.copy(); hold0[2, 3] += neck
    c1 = hold0[:3, 3] - raw_p[pk]
    v = (P['T_world_pad'][sel, :3, 3] - sm)
    v_dev = np.linalg.norm(v - v.mean(0), axis=1) * 1000
    say(f"B4 锚点验证: hold0(=placed.init+颈高)={np.round(hold0[:3,3],4).tolist()}m; carry 段 (pair−sm) 恒定性 max偏差={v_dev.max():.2f}mm; |(pair−sm) − (hold0−raw_p[pick])| p50={np.median(np.linalg.norm(v-c1,axis=1))*1000:.1f} mm")
    say(f"   placed.init(米)={np.round(init[:3,3],4).tolist()} ras_units_per_meter={units2}; 与 package 支撑面 z={0.7244:.4f} 对照: init.z+颈高={hold0[2,3]:.4f}m")

    say('\n# C. 腕→指垫工具偏置')
    wj = T['world_joints']; wrist = wj[:, 0]
    jsel = [i_of[f] for f in (r['frame'] for r in rows)]
    isel = np.searchsorted(fr_p, [r['frame'] for r in rows])
    off_r = T['T_world_pad_retarget'][jsel, :3, 3] - wrist[jsel]
    off_p = P['T_world_pad'][isel, :3, 3] - wrist[jsel]
    Lr = np.linalg.norm(off_r, axis=1) * 1000
    Lp = np.linalg.norm(off_p, axis=1) * 1000
    orr = np.einsum('fij,fj->fi', T['T_world_pad_retarget'][jsel, :3, :3].transpose(0, 2, 1), off_r)
    say(f"C1 retarget: |pad−wrist| p50={np.median(Lr):.1f} p95={np.quantile(Lr,.95):.1f} max={Lr.max():.1f}mm; pad系内偏置中位 [{np.median(orr[:,0]):.4f},{np.median(orr[:,1]):.4f},{np.median(orr[:,2]):.4f}] m（svd 根位随开合变化，非定值）")
    say(f"C2 pair:     |pad−wrist| p50={np.median(Lp):.1f} p95={np.quantile(Lp,.95):.1f} max={Lp.max():.1f}mm")
    for k in ['prepick', 'carry', 'release_blend', 'withdraw']:
        m = np.array([r['seg'] == k for r in rows])
        if m.any():
            say(f"   [{k}] |pair_pad−wrist| p50={np.median(Lp[m]):.1f} p95={np.quantile(Lp[m],.95):.1f} mm; |ret_pad−wrist| p50={np.median(Lr[m]):.1f} mm")

    say('\n# D. 回投（相机 dense w2c + K，720x368 QC 帧）')
    say('D1 链自洽: world_joints 投影 vs tracking 自带 uv_px（同一手，EF3R K→RAS K 缩放）')
    duv = np.full((len(fr_t), 21), np.nan)
    for k in range(len(fr_t)):
        uvw, _ = project(K, w2c[k, :3, :3], w2c[k, :3, 3], wj[k])
        duv[k] = np.linalg.norm(uvw - T['uv_px'][k], axis=1)
    vm = valid
    say(f"   全 21 关节 vs uv_px: p50={np.nanmedian(duv[vm]):.2f} p95={np.nanquantile(duv[vm],.95):.2f} max={np.nanmax(duv[vm]):.2f} px (valid 帧)")
    # pair vs retarget 的旋转差：轴角中位（判断 ~180° 是否为固定翻转）
    dR = P['T_world_pad'][isel, :3, :3].transpose(0, 2, 1) @ T['T_world_pad_retarget'][jsel, :3, :3]
    rv = Rotation.from_matrix(dR).as_rotvec()
    angm = np.linalg.norm(rv, axis=1) * 180 / np.pi
    med = Rotation.from_rotvec(np.median(rv, axis=0))
    say(f"   pair vs retarget 旋转差 rotvec 中位: 轴={np.round(med.as_rotvec()/np.linalg.norm(med.as_rotvec()),3).tolist()} 角={np.degrees(np.linalg.norm(med.as_rotvec())) if True else 0:.1f}°; 逐帧角差 p50={np.median(angm):.1f}°")
    say('D2 物体回投: mesh@T_world_object vs 烧瓶 SAM3 掩码（独立观测证据）')
    glb = trimesh.load(PKG / 'small_flask_textured_metric.glb', force='mesh', process=False)
    V = glb.vertices
    bench = json.loads((PKG / 'geometry.json').read_text())['supports']['source_black_bench']
    say(f"   mesh 顶点 {len(V)}, bounds(m)={np.round(glb.bounds,4).tolist()}; bench center={bench['center']} half={bench['half_extents']}")
    obj_rows = []
    for i, f in enumerate(fr_p):
        j = i_of.get(f)
        R, p = P['T_world_object'][i, :3, :3], P['T_world_object'][i, :3, 3]
        Wv = V @ R.T + p
        uv_o, z_o = project(K, w2c[i, :3, :3], w2c[i, :3, 3], Wv)
        mk = M['masks'][i].astype(bool)
        if mk.sum() == 0:   # 空掩码帧：距离场无零像素，distanceTransform 返回 inf
            obj_rows.append(dict(frame=int(f), vert_inside_frac=np.nan,
                                 centroid_to_mask_px=np.nan, z_centroid=np.nan,
                                 mask_area=0, observed=False))
            continue
        omf = mask_dist_field(mk)
        ins = np.zeros(len(uv_o), bool)
        fin = in_frame(uv_o)
        x = np.clip(np.round(uv_o[fin, 0]).astype(int), 0, 719)
        y = np.clip(np.round(uv_o[fin, 1]).astype(int), 0, 367)
        ins[fin] = mk[y, x]
        cen_uv, _ = project(K, w2c[i, :3, :3], w2c[i, :3, 3], p[None])
        cen_px = px_dist(omf, cen_uv)[0]
        obj_rows.append(dict(frame=int(f), vert_inside_frac=float(ins.mean()),
                             centroid_to_mask_px=float(cen_px), z_centroid=float(z_o.mean()),
                             mask_area=int(M['mask_area_px'][i]), observed=bool(M['observed'][i])))
    with (OUT / 'object_checks.csv').open('w', newline='') as fh:
        wtr = _csv.DictWriter(fh, fieldnames=list(obj_rows[0].keys()))
        wtr.writeheader(); wtr.writerows(obj_rows)
    ov = np.array([r['vert_inside_frac'] for r in obj_rows], float)
    cp = np.array([r['centroid_to_mask_px'] for r in obj_rows], float)
    ob = np.array([r['observed'] for r in obj_rows])
    say(f"   全 310 帧: 顶点入掩码比例 p50={np.nanmedian(ov):.2f} p95={np.nanquantile(ov,.95):.2f}; 质心→掩码 px p50={np.nanmedian(cp):.1f} p95={np.nanquantile(cp,.95):.1f}")
    say(f"   掩码 observed=True 的 {ob.sum()} 帧: 顶点入掩码 p50={np.nanmedian(ov[ob]):.2f}; 质心px p50={np.nanmedian(cp[ob]):.1f}")
    say('D3 深度对拍: RAS depth png（keyframe 7/8/9/10 → F543/621/699/777），metres=value/1000/ras_per_ef3r_meter(0.58946)')
    depth_rows = []
    for kf, f in [(7, 543), (8, 621), (9, 699), (10, 777)]:
        dp = cv2.imread(str(RAS / f'depth/{kf}.png'), cv2.IMREAD_UNCHANGED).astype(float)
        i = int(np.searchsorted(fr_p, f))
        R, p = P['T_world_object'][i, :3, :3], P['T_world_object'][i, :3, 3]
        Wv = V @ R.T + p
        uv_o, z_o = project(K, w2c[i, :3, :3], w2c[i, :3, 3], Wv)
        fin = in_frame(uv_o)
        x = np.clip(np.round(uv_o[fin, 0]).astype(int), 0, 719)
        y = np.clip(np.round(uv_o[fin, 1]).astype(int), 0, 367)
        dr = dp[y, x] / 1000.0 / 0.5894632847209771
        j = i_of.get(f)
        uw, zw = project(K, w2c[j, :3, :3], w2c[j, :3, 3], wj[j])
        finh = in_frame(uw)
        xh = np.clip(np.round(uw[finh, 0]).astype(int), 0, 719)
        yh = np.clip(np.round(uw[finh, 1]).astype(int), 0, 367)
        dh = dp[yh, xh] / 1000.0 / 0.5894632847209771
        row = dict(frame=int(f), obj_z_pair_m=float(z_o.mean()), obj_z_ras_median_m=float(np.median(dr)),
                   hand_z_m=float(np.median(zw[finh])) if finh.any() else np.nan,
                   hand_z_ras_median_m=float(np.median(dh)) if finh.any() else np.nan)
        depth_rows.append(row)
        say(f"   F{f}: 物体 pair z={row['obj_z_pair_m']:.3f}m vs RAS 深度中位 {row['obj_z_ras_median_m']:.3f}m; 手 z={row['hand_z_m']:.3f} vs RAS {row['hand_z_ras_median_m']:.3f}m")
    with (OUT / 'depth_checks.csv').open('w', newline='') as fh:
        wtr = _csv.DictWriter(fh, fieldnames=list(depth_rows[0].keys()))
        wtr.writeheader(); wtr.writerows(depth_rows)

    say('D3b 独立真值: RAS 深度直接采烧瓶掩码像素（不经任何投影），vs pair 物体 z 与原手 z')
    mrows = []
    for kf, f in [(7, 543), (8, 621), (9, 699), (10, 777)]:
        dp = cv2.imread(str(RAS / f'depth/{kf}.png'), cv2.IMREAD_UNCHANGED).astype(float)
        i = int(np.searchsorted(fr_p, f))
        j = i_of.get(f)
        mk = M['masks'][i].astype(bool)
        dm = dp[mk] / 1000.0 / 0.5894632847209771
        Xh = wj[j] * 0.5894632847209771
        zh = (Xh @ w2c[j, :3, :3].T + w2c[j, :3, 3])[:, 2]
        row = dict(frame=int(f), flask_z_ras_median_m=float(np.median(dm)),
                   pair_obj_z_m=float(P['T_world_object'][i, 2, 3]),
                   ret_hand_z_median_m=float(np.median(zh)),
                   seg=('prepick' if f < pick_anchor else 'carry' if f < release else 'release'))
        mrows.append(row)
        say(f"   F{f}: 烧瓶真值深度(RAS 掩码)={row['flask_z_ras_median_m']:.3f}m | pair.T_world_object 平移.z={row['pair_obj_z_m']:.3f}m | 原手腕簇 z 中位={row['ret_hand_z_median_m']:.3f}m")
    say('D3c 烧瓶真值世界轨迹（掩码+RAS 深度+相机反投影，米制）vs pair.T_world_object / 原手')
    iK = np.linalg.inv(K)
    trows = []
    for kf, f in [(7, 543), (8, 621), (9, 699), (10, 777)]:
        dp = cv2.imread(str(RAS / f'depth/{kf}.png'), cv2.IMREAD_UNCHANGED).astype(float)
        i = int(np.searchsorted(fr_p, f))
        j = i_of.get(f)
        mk = M['masks'][i].astype(bool)
        ys, xs = np.nonzero(mk)
        d_m = dp[ys, xs] / 1000.0 / 0.5894632847209771          # EF3R 米制深度
        rays = np.c_[xs, ys, np.ones(len(xs))] @ iK.T
        Xc_ras = rays * (d_m * 0.5894632847209771)[:, None]      # RAS 单位相机系
        R, t = w2c[j, :3, :3], w2c[j, :3, 3]
        Xw_ras = (Xc_ras - t) @ R                                 # 世界(RAS 单位)
        Xw = Xw_ras / 0.5894632847209771                          # 世界(米)
        true_p = np.median(Xw, axis=0)
        pair_p = P['T_world_object'][i, :3, 3]
        hand_p = np.median(wj[j], axis=0)
        trows.append(dict(frame=int(f), true_x=true_p[0], true_y=true_p[1], true_z=true_p[2],
                          pair_x=pair_p[0], pair_y=pair_p[1], pair_z=pair_p[2],
                          hand_x=hand_p[0], hand_y=hand_p[1], hand_z=hand_p[2],
                          true_vs_pair_mm=float(np.linalg.norm(true_p - pair_p) * 1000),
                          true_vs_hand_mm=float(np.linalg.norm(true_p - hand_p) * 1000)))
        r = trows[-1]
        say(f"   F{f}: 真值=({r['true_x']:.3f},{r['true_y']:.3f},{r['true_z']:.3f})m  pair=({r['pair_x']:.3f},{r['pair_y']:.3f},{r['pair_z']:.3f})m  原手中位=({r['hand_x']:.3f},{r['hand_y']:.3f},{r['hand_z']:.3f})m  真值vs pair={r['true_vs_pair_mm']:.0f}mm 真值vs原手={r['true_vs_hand_mm']:.0f}mm")
    with (OUT / 'flask_true_track.csv').open('w', newline='') as fh:
        wtr = _csv.DictWriter(fh, fieldnames=list(trows[0].keys()))
        wtr.writeheader(); wtr.writerows(trows)

    with (OUT / 'depth_mask_truth.csv').open('w', newline='') as fh:
        wtr = _csv.DictWriter(fh, fieldnames=list(mrows[0].keys()))
        wtr.writeheader(); wtr.writerows(mrows)

    say('\n# E. 关键帧叠加图（QC 帧 720x368）')
    want = [531, 545, 552, 585, 621, 699, 777, 804, 825, 835, 840]
    for f in want:
        i = int(np.searchsorted(fr_p, f))
        j = i_of.get(f)
        img = cv2.imread(str(QC / f'{f-531:06d}.jpg')).copy()
        R, p = P['T_world_object'][i, :3, :3], P['T_world_object'][i, :3, 3]
        Wv = V @ R.T + p
        uv_o, _ = project(K, w2c[i, :3, :3], w2c[i, :3, 3], Wv)
        for x, y in uv_o[np.isfinite(uv_o).all(1)]:
            cv2.circle(img, (int(x), int(y)), 1, (0, 255, 255), -1)     # mesh 黄
        if j is not None:
            uvj, _ = project(K, w2c[j, :3, :3], w2c[j, :3, 3], wj[j, [0, 4, 8]])
            for x, y in uvj[np.isfinite(uvj).all(1)]:
                cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), -1)   # 原手关节 红
            uvr, _ = project(K, w2c[j, :3, :3], w2c[j, :3, 3], T['T_world_pad_retarget'][j, :3, 3][None])
            if in_frame(uvr)[0]:
                cv2.circle(img, (int(uvr[0, 0]), int(uvr[0, 1])), 5, (255, 0, 255), -1)  # retarget pad 品红
        uvp, _ = project(K, w2c[i, :3, :3], w2c[i, :3, 3], P['T_world_pad'][i, :3, 3][None])
        if in_frame(uvp)[0]:
            cv2.circle(img, (int(uvp[0, 0]), int(uvp[0, 1])), 5, (0, 255, 0), -1)        # 写入 pad 绿
        cv2.putText(img, f'F{f} yellow=objmesh red=handj0/j4/j8 magenta=retpad green=pairpad',
                    (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.imwrite(str(OUT / f'overlay_F{f}.png'), img)
    say(f'   已写 {len(want)} 张 overlay_F*.png')

    with (OUT / 'pad_checks.csv').open('w', newline='') as fh:
        wtr = _csv.DictWriter(fh, fieldnames=['frame', 'seg', 'filled', 'pad_diff_mm', 'pad_rot_diff_deg'])
        wtr.writeheader(); wtr.writerows(rows)
    (OUT / 'forensic_log.txt').write_text('\n'.join(log) + '\n')
    say(f'\n输出目录: {OUT}')


if __name__ == '__main__':
    main()
