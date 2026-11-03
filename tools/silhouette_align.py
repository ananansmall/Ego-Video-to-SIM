#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""剪影对齐: 视频对齐的轻量重做 (Stage 4 老代码已废弃, 不复活)。

T7 归因结论: M2 原始 IoU 的误差大头是位置 (35-50%), 而单纯把 mesh 质心
平移到 mask 点云质心就能拿回大部分 (实测 wx 桌 0.26→0.63)。本模块把这
个思路做成管线出口步骤:

  对每个实例, 在它的锚定/最优帧上:
    1. 渲染当前位姿剪影, 与该帧同类真实 mask 算 IoU (与 M2 完全同源:
       同一渲染器、同一 IoU 函数、同一 best-mask 口径 —— 对齐和指标
       不许各说各话);
    2. warm start = 候选 mask 点云质心平移 (T7 增益的来源), 再围绕它
       做小网格细化;
    3. 限幅 ±MAX_SHIFT, 只在平均 IoU 提升 >= MIN_GAIN 时接受。
  不缩放不旋转 —— 尺度归 T6 先验门禁, 旋转归倒置翻正, 单一职责。

用法:
  python tools/silhouette_align.py <scene_dir> [--apply]
  (mainv3 出口自动调用; --no_silhouette_align 关闭)
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

MAX_SHIFT = 0.5     # xy 平移限幅 (m) —— 对齐是"贴准", 不是"搬走"
MAX_DZ = 0.05       # z 平移限幅 (m) —— 竖直是重力/地面机制的职责, 图像
                    # 剪影匹配出的 dz 会把桌子拉到地下 (实测 wx-v06: warm
                    # start 的 z 分量 -0.718m 直接砸穿地板), 必须硬限幅
MIN_GAIN = 0.02     # 平均 IoU 最小提升才接受 (防噪声追逐)
COARSE = 0.12       # 粗搜索步长 (m)
FINE = 0.04         # 细搜索步长 (m)
MAX_FRAMES = 2      # 每实例最多验证帧数 (防过拟合单帧)

SKIP_CATS = {"floor"}   # 地板是对齐的参考平面, 不参与


def _load_masks(D):
    """pre-dedup masks + world_points (质心热启动要用)。"""
    p = os.path.join(D, "_pre_dedup_masks.pkl")
    if not os.path.isfile(p):
        return None, None
    with open(p, "rb") as f:
        data = pickle.load(f)
    return data.get("all_masks"), data.get("world_points")


def _support_children(relations):
    """从关系表建支撑森林: {支撑体名: [直接被支撑物名]}。"""
    ch = {}
    for name, rel in (relations or {}).items():
        if rel.startswith("supported by "):
            sup = rel[len("supported by "):].strip()
            if sup and sup not in ("floor", "ground", "wall", "other objects", ""):
                ch.setdefault(sup, []).append(name)
    return ch


def _subtree(root, children):
    """支撑子树: root 自身 + 传递被支撑物 (桌子挪, 桌上东西一起挪)。"""
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(children.get(n, []))
    return out


def _overlap_pairs(inst, frac=0.15):
    """AABB 交集体积/较小者 > frac 的对 (与 verify_instances 口径一致)。"""
    infos = []
    for c, l in inst.items():
        for i, x in enumerate(l):
            m = x["original_mesh"].copy()
            m.apply_transform(np.asarray(x["T"], float))
            infos.append((f"{c}_{i}", m.bounds))
    pairs = set()
    for a in range(len(infos)):
        for b in range(a + 1, len(infos)):
            (na, ba), (nb, bb) = infos[a], infos[b]
            ox = min(ba[1][0], bb[1][0]) - max(ba[0][0], bb[0][0])
            oy = min(ba[1][1], bb[1][1]) - max(ba[0][1], bb[0][1])
            oz = min(ba[1][2], bb[1][2]) - max(ba[0][2], bb[0][2])
            if ox <= 0 or oy <= 0 or oz <= 0:
                continue
            va = float((ba[1][0]-ba[0][0])*(ba[1][1]-ba[0][1])*(ba[1][2]-ba[0][2]))
            vb = float((bb[1][0]-bb[0][0])*(bb[1][1]-bb[0][1])*(bb[1][2]-bb[0][2]))
            if ox*oy*oz / max(min(va, vb), 1e-9) > frac:
                pairs.add((na, nb) if na < nb else (nb, na))
    return pairs


def align_scene(D, apply=True, verbose=True):
    """对场景 D 做剪影对齐。返回 (all_instances, report)。"""
    from tools.eval_pipeline import _iou, _load_cam
    from tools.silhouette_renderer import MeshRenderer

    cam = _load_cam(D)
    if cam is None:
        return None, {"skipped": "缺 intrinsic/extrinsic/color 产物"}
    K, exts, H, W = cam
    all_masks, wp = _load_masks(D)
    if not all_masks:
        return None, {"skipped": "缺 _pre_dedup_masks.pkl"}

    pkl = os.path.join(D, "all_instances.pkl")
    blob = pickle.load(open(pkl, "rb"))
    wrapped = isinstance(blob, dict) and isinstance(blob.get("all_instances"), dict)
    inst = blob["all_instances"] if wrapped else blob
    opt_frames = blob.get("all_optimal_frame_ids") or {} if wrapped else {}

    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    ren = MeshRenderer(K, W, H)

    # 候选 mask 索引: (cat, frame_id) -> [mask...]
    cand_idx = {}
    for c, tracks in all_masks.items():
        for tr in tracks:
            for m in tr:
                mr = np.asarray(m["mask"])
                if mr.shape[:2] != (H, W):
                    continue
                cand_idx.setdefault((c, m["frame_id"]), []).append(mr > 0)

    report = {"instances": [], "skipped": []}
    n_accept = 0
    # 支撑图 + 基线穿模对: 对齐移动的是支撑子树 (桌子挪, 桌上东西一起挪);
    # 移动产生新穿模对 → 整组拒绝 (实测 121: table_1 单独挪 0.38m, 碗杯
    # 没跟 → 穿模 45%/65%)。
    try:
        rels = json.load(open(os.path.join(D, "final_relations.json")))
    except Exception:
        rels = {}
    children = _support_children(rels)
    base_pairs = _overlap_pairs(inst)
    name_map = {f"{c}_{i}": (c, i) for c, l in inst.items() for i in range(len(l))}

    def _set_T(name, T_new):
        c, i = name_map[name]
        inst[c][i]["T"] = T_new

    def _get_T(name):
        c, i = name_map[name]
        return np.asarray(inst[c][i]["T"], float)

    for c, lst in inst.items():
        if c.lower() in SKIP_CATS:
            continue
        for i, x in enumerate(lst):
            name = f"{c}_{i}"
            frames = list(opt_frames.get(c) or [])
            f0 = frames[i] if i < len(frames) else (frames[0] if frames else None)
            frames_use = [f for f in ([f0] if f0 is not None else [])
                          if isinstance(f, (int, np.integer)) and f < len(exts)
                          and (c, int(f)) in cand_idx][:MAX_FRAMES]
            if not frames_use and f0 is not None:
                # 最优帧没有该类候选 mask (导入资产常见: 它的最优帧来自捐赠
                # 跑) → 扩到该类任意有 mask 的帧再试 (实测 wx-v06 导入椅在
                # 原最优帧 IoU=0, 换帧后有部分可见)
                frames_use = [f for f in sorted({int(k[1]) for k in cand_idx
                                                 if k[0] == c})
                              if f < len(exts)][:MAX_FRAMES]
            if not frames_use:
                report["skipped"].append({"instance": name, "why": "无候选mask帧"})
                continue

            T = np.asarray(x["T"], float)
            mesh_local = x["original_mesh"]

            def _score(T_try):
                """多帧平均 best-mask IoU (与 M2 口径一致)。"""
                vals = []
                for f in frames_use:
                    try:
                        _, _, mk = ren.render_mesh(mesh_local, T_try, exts[int(f)])
                    except Exception:
                        return 0.0
                    m_ren = np.asarray(mk) > 0
                    if m_ren.sum() == 0:
                        vals.append(0.0)
                        continue
                    cands = cand_idx[(c, int(f))]
                    vals.append(max((_iou(m_ren, mr) for mr in cands), default=0.0))
                return float(np.mean(vals)) if vals else 0.0

            base = _score(T)
            # warm start: 用候选 mask 点云质心 (T7 平移对齐的增益来源)
            mw = mesh_local.copy()
            mw.apply_transform(T)
            mesh_c = mw.vertices.mean(axis=0)
            warm_shifts = []
            for f in frames_use:
                for mr in cand_idx[(c, int(f))]:
                    try:
                        p = wp[int(f)][mr]
                    except Exception:
                        continue
                    p = p[np.all(np.isfinite(p), axis=-1)]
                    if len(p) < 10:
                        continue
                    warm_shifts.append(p.mean(axis=0) - mesh_c)
            # 候选平移集: 质心热启动 (取各帧中位数更稳) + 围绕它的网格
            shifts = []
            if warm_shifts:
                w = np.median(np.stack(warm_shifts), axis=0)
                w = np.clip(w, [-MAX_SHIFT, -MAX_SHIFT, -MAX_DZ],
                            [MAX_SHIFT, MAX_SHIFT, MAX_DZ])
                shifts.append(w)
                for dx in (-COARSE, 0, COARSE):
                    for dy in (-COARSE, 0, COARSE):
                        s = w + np.array([dx, dy, 0.0])
                        if np.linalg.norm(s[:2]) <= MAX_SHIFT:
                            shifts.append(s)
            if not shifts:
                # 无点云可用 → 以 0 为中心的小网格
                for dx in np.arange(-COARSE, COARSE + 1e-9, COARSE):
                    for dy in np.arange(-COARSE, COARSE + 1e-9, COARSE):
                        shifts.append(np.array([dx, dy, 0.0]))

            best_T, best_iou = T, base
            b0 = mesh_local.copy()
            b0.apply_transform(T)
            bottom0 = float(b0.bounds[0][2])   # 原底面高度: 拒绝砸地
            for s in shifts:
                A = np.eye(4)
                A[:3, 3] = s
                T_try = A @ T
                mb = mesh_local.copy()
                mb.apply_transform(T_try)
                if float(mb.bounds[0][2]) < bottom0 - 0.02:
                    continue                   # 会砸得更深 → 拒绝
                v = _score(T_try)
                if v > best_iou:
                    best_T, best_iou = T_try, v
            # 细化: 围绕当前最优 ±FINE
            cur_s = best_T[:3, 3] - T[:3, 3]
            for dx in (-FINE, 0, FINE):
                for dy in (-FINE, 0, FINE):
                    s = cur_s + np.array([dx, dy, 0.0])
                    if np.linalg.norm(s[:2]) > MAX_SHIFT or abs(s[2]) > MAX_DZ:
                        continue
                    A = np.eye(4)
                    A[:3, 3] = s
                    T_try = A @ T
                    mb = mesh_local.copy()
                    mb.apply_transform(T_try)
                    if float(mb.bounds[0][2]) < bottom0 - 0.02:
                        continue
                    v = _score(T_try)
                    if v > best_iou:
                        best_T, best_iou = T_try, v

            gain = best_iou - base
            shift_v = best_T[:3, 3] - T[:3, 3]
            entry = {"instance": name, "frames": [int(f) for f in frames_use],
                     "iou_before": round(base, 3), "iou_after": round(best_iou, 3),
                     "shift": np.round(shift_v, 3).tolist(),
                     "accepted": bool(gain >= MIN_GAIN)}
            if entry["accepted"]:
                # 支撑子树整体平移
                group = _subtree(name, children)
                gset = set(group)
                old_Ts = {g: _get_T(g) for g in group}
                _set_T(name, best_T)
                for g in group:
                    if g == name:
                        continue
                    Tg = _get_T(g)
                    Tg2 = Tg.copy()
                    Tg2[:3, 3] += shift_v
                    _set_T(g, Tg2)
                # 新增穿模拒绝 (组内相对位置不变, 只有组对组外的新对要查)
                new_pairs = _overlap_pairs(inst)
                bad = [p for p in (new_pairs - base_pairs)
                       if p[0] in gset or p[1] in gset]
                if bad:
                    for g, Tg in old_Ts.items():
                        _set_T(g, Tg)
                    entry["accepted"] = False
                    entry["rejected_reason"] = f"新增穿模: {bad[:2]}"
                else:
                    base_pairs = new_pairs
                    n_accept += 1
                    for g in group[1:]:
                        entry.setdefault("moved_with", []).append(g)
            report["instances"].append(entry)
            if verbose:
                print(f"   {'✅' if entry['accepted'] else '➖'} {name}: "
                      f"IoU {base:.3f}→{best_iou:.3f} "
                      f"shift={entry['shift']}", flush=True)

    report["n_accepted"] = n_accept
    report["n_instances"] = len(report["instances"])
    if apply and wrapped and n_accept:
        blob["all_instances"] = inst
        pickle.dump(blob, open(pkl, "wb"))
        from mainv3 import save_final_glb
        save_final_glb(inst, D, filename="final_scene_stage5.glb")
    return (inst if apply else None), report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_dir")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    _, rep = align_scene(a.scene_dir, apply=a.apply)
    print(json.dumps({k: v for k, v in rep.items() if k != "instances"},
                     ensure_ascii=False))
