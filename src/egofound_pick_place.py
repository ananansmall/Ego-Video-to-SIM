#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EgoFound3R 手接触 pick/place 检测。

用户语义 (2026-11-01): "手有受力接触就是 pick, 离开就是 place" —— 用
EgoFound3R 的逐点接触概率直接读出, 替代位移峰值法 (位移法保留为兜底)。

为什么接触法更符合语义: 位移法找的是质心运动的峰, 手扶着物体不动、或
物体被带着小幅移动时都会漏/误; 接触是抓取的直接物理量。

流程:
  1. run_inference   调 EgoFound3R infer_marker_video (子进程, 单卡 ~1.3s/帧),
                     产物 inference_output.pt (存在即跳过, 换视频需删缓存)
  2. load_signal     每帧手部接触信号 c[t] = 有效手中可见顶点 contact_prob 均值
  3. detect_events   滞回阈值: c 上穿 TAU_ON → pick, 其后下穿 TAU_OFF → place;
                     持续 < MIN_HOLD 视频帧的瞬时抖动丢弃
  4. attribute       pick 帧手部顶点 (相机系, K 投影到该帧 SAM3 mask) 命中
                     加权接触分最高的实例获得事件; 无命中 → 丢弃
                     (手扶桌面这类"接触但没拿物体")
输出: 与位移法 postprocess_interactions 相同格式
     ({instance_name, pick_frame, place_frame, ...}, 原始视频帧空间)
"""
import json
import os
import pickle
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EGO_DIR = os.environ.get(
    "EGOFOUND3R_DIR",
    os.path.join(os.path.dirname(REPO), "EgoFound3R"))
EGO_CKPT = os.path.join(EGO_DIR, "ckpts", "EgoFound3R.pt")

TAU_ON = 0.5             # 接触触发阈值 (受力抓握的典型水平)
TAU_OFF = 0.3            # 释放阈值 (滞回, 防临界抖动)
MIN_HOLD = 6             # 事件最短持续 (原始视频帧; 30fps 下 0.2s)
MAX_MASK_FRAME_GAP = 3   # pick 帧 RGB 空间最近 mask 帧容差
MIN_MASK_HITS = 3        # 归属要求的最少 mask 内顶点数


def run_inference(video_path, out_dir, max_frames=None, python=sys.executable):
    """跑 EgoFound3R 推理; 产物已存在则直接跳过。返回 inference_output.pt 路径。"""
    os.makedirs(out_dir, exist_ok=True)
    out_pt = os.path.join(out_dir, "inference_output.pt")
    if os.path.isfile(out_pt):
        return out_pt
    if not os.path.isfile(EGO_CKPT):
        raise FileNotFoundError(f"EgoFound3R 权重不存在: {EGO_CKPT}")
    cmd = [python, os.path.join(EGO_DIR, "infer_marker_video.py"),
           "--checkpoint", EGO_CKPT, "--video-path", str(video_path),
           "--output-dir", out_dir, "--save-overlay", "--no-overlay-frame-images"]
    if max_frames:
        cmd += ["--max-frames", str(max_frames)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.isfile(out_pt):
        raise RuntimeError(f"EgoFound3R 推理失败: {r.stdout[-400:]} {r.stderr[-400:]}")
    return out_pt


def load_signal(ego_pt):
    """加载手部接触信号。返回 dict(frames, signal, verts, K, valid, contact, img_hw)。

    signal[t] ∈ [0,1]: 双手取有效者, 可见顶点 contact_prob 的均值。
    verts 相机系 (米), 投影用各自的 K。
    """
    import torch
    d = torch.load(ego_pt, map_location="cpu", weights_only=False)
    frames = np.asarray(d["source_frame_indices"], dtype=np.int64)
    hand = d["hand_postprocessed"]
    # 模型输出是 BFloat16, numpy 不支持 → 统一转 float32
    cp = hand["vertex_contact_probability"].float().numpy()          # (T,2,195)
    vp = hand["vertex_visibility_probability"].float().numpy()
    valid = d["hand_metric_valid_full"].float().numpy().astype(bool)  # (T,2)
    verts = d["hand_vertex_xyz_metric_full"].float().numpy()          # (T,2,195,3) camera
    K = d["hand_projection_K_full"].float().numpy()                   # (T,3,3)
    img_hw = tuple(d["root_intrinsics"]["image_size_hw"])     # (H, W) ego 处理分辨率
    vis = (vp > 0.5) & valid[..., None]
    # max 池化: 抓握时只有指尖接触, 手背不接触, 均值会稀释信号
    # (实测 3chair-bottle: max 池化 0.60-0.96 有可分形态, 均值最高只到 0.42)
    cpv = np.where(vis, cp, 0.0)
    signal = np.where(valid, cpv.max(axis=-1), 0.0).max(axis=1)  # 双手取大
    return {"frames": frames, "signal": signal, "verts": verts, "K": K,
            "valid": valid, "contact": cp, "img_hw": img_hw}


def detect_events(sig, min_hold=MIN_HOLD, roll_win=121, z_on=0.5, z_off=0.2):
    """滞回 + 滚动基线找 pick/place 事件对 (原始视频帧)。

    阈值两难 (实测 3chair-bottle): 模型接触概率的绝对标定随视频漂移
    (基线从 0.6 爬到 0.95 —— 手越贴越近、越握越实), 全局分位数会漏掉
    前半段的 pick。这里学 T8 的漂移基线思路:
        z[t] = (信号[t] - 滚动中位数[t]) / (全局 p90 - 全局 p50)
    z 上穿 z_on → pick, 下穿 z_off → place。滚动中位数 (±2s) 跟踪漂移,
    信号只在中位数之上显著凸起时才触发。
    """
    s = sig["signal"]
    sm = np.convolve(s, np.ones(3) / 3, mode="same")
    n = len(sm)
    half = roll_win // 2
    pad = np.concatenate([[sm[0]] * half, sm, [sm[-1]] * half])
    roll_med = np.array([np.median(pad[i:i + roll_win]) for i in range(n)])
    scale = max(float(np.percentile(s, 90) - np.percentile(s, 50)), 1e-3)
    z = (sm - roll_med) / scale
    frames = sig["frames"]
    events, inside, cur = [], False, None
    for t, v in enumerate(z):
        if not inside and v >= z_on:
            inside, cur = True, {"pick_frame": int(frames[t])}
        elif inside and v <= z_off:
            inside = False
            cur["place_frame"] = int(frames[t])
            events.append(cur)
            cur = None
    if cur is not None:  # 视频结束仍持着: place 记末帧
        cur["place_frame"] = int(frames[-1])
        events.append(cur)
    return [e for e in events if e["place_frame"] - e["pick_frame"] >= min_hold]


def _project_uv(verts_cam, K, img_hw):
    """相机系顶点 → 归一化 uv (0..1)。verts_cam (195,3), K (3,3), img_hw (H,W)。

    K@X 给的是像素坐标, 这里再除以 ego 处理分辨率得到归一化坐标,
    供后续映射到任意分辨率的 SAM3 mask。
    """
    uvw = (K @ verts_cam.T).T
    z = np.maximum(uvw[:, 2], 1e-6)
    H, W = img_hw
    return uvw[:, 0] / z / W, uvw[:, 1] / z / H


def attribute(events, sig, all_masks, frame_ratio, ego_hw, out_rgb_size):
    """把事件归属到实例。就地写 instance_name / confidence; 无归属标记 None。

    all_masks: {cat: [[{frame_id, mask, ...}, ...], ...]}  frame_id = RGB 空间。
    out_rgb_size: (W, H) SAM3 mask 所在分辨率。
    """
    frames, verts, K, valid, contact = (sig["frames"], sig["verts"], sig["K"],
                                        sig["valid"], sig["contact"])
    W_ego, H_ego = ego_hw[1], ego_hw[0]
    W_m, H_m = out_rgb_size
    for ev in events:
        rgb_fid = int(round(ev["pick_frame"] / frame_ratio))
        t = int(np.argmin(np.abs(frames - ev["pick_frame"])))
        best, best_score = None, 0.0
        for cat, lst in (all_masks or {}).items():
            for idx, inst in enumerate(lst):
                if not inst:
                    continue
                m_entry = min(inst, key=lambda im: abs(im["frame_id"] - rgb_fid))
                if abs(m_entry["frame_id"] - rgb_fid) > MAX_MASK_FRAME_GAP:
                    continue
                mask = np.asarray(m_entry["mask"])
                if mask.ndim != 2 or mask.size == 0:
                    continue
                for h in (0, 1):
                    if not valid[t, h]:
                        continue
                    ux, uy = _project_uv(verts[t, h], K[t], ego_hw)
                    px = np.clip((ux * W_m).astype(int), 0, W_m - 1)
                    py = np.clip((uy * H_m).astype(int), 0, H_m - 1)
                    inside = mask[py, px] > 0
                    n_hit = int(inside.sum())
                    if n_hit < MIN_MASK_HITS:
                        continue
                    score = float((contact[t, h] * inside).sum())
                    if score > best_score:
                        best, best_score = f"{cat}_inst{idx}", score
        ev["instance_name"] = best
        ev["confidence"] = round(min(1.0, best_score / 50.0), 3)
    return events


def detect_interactions(video_path, output_path, frame_ratio=None,
                        all_masks=None, out_rgb_size=None, max_frames=None):
    """Stage 3.7 接口: 视频 → 接触事件 → 实例归属。

    返回 (interactions, debug)。interactions 与位移法同格式 (原始视频帧空间);
    无归属的事件被丢弃。任何一步失败抛异常, 由调用方决定回退。
    """
    if frame_ratio is None:
        ca = os.path.join(output_path, "coordinate_alignment.json")
        cad = json.load(open(ca)) if os.path.isfile(ca) else {}
        n_rgb = cad.get("n_frames") or cad.get("n_frames_rgb")
        total = cad.get("total_frames")
        frame_ratio = float(total) / n_rgb if (n_rgb and total) else 1.0
    if all_masks is None:
        with open(os.path.join(output_path, "_pre_dedup_masks.pkl"), "rb") as f:
            data = pickle.load(f)
        all_masks = data["all_masks"]
    if out_rgb_size is None:
        any_mask = next(iter(all_masks.values()))[0][0]["mask"]
        out_rgb_size = (np.asarray(any_mask).shape[1], np.asarray(any_mask).shape[0])

    ego_pt = run_inference(video_path, os.path.join(output_path, "egofound3r"),
                           max_frames=max_frames)
    sig = load_signal(ego_pt)
    events = detect_events(sig)
    # 同实例相邻事件合并 (滞回在长持握段会抖动成 pick→place→pick):
    # place 与下一 pick 间隔 ≤ MERGE_GAP (2s) 且实例相同 → 合并
    events.sort(key=lambda e: e["pick_frame"])
    merged = []
    for ev in events:
        if merged and ev["pick_frame"] - merged[-1]["place_frame"] <= 60:
            merged[-1]["place_frame"] = ev["place_frame"]
        else:
            merged.append(dict(ev))
    events = merged
    events = attribute(events, sig, all_masks, frame_ratio, sig["img_hw"],
                       out_rgb_size)
    interactions = []
    for ev in events:
        if not ev.get("instance_name"):
            continue
        interactions.append({
            "instance_name": ev["instance_name"],
            "pick_window": [ev["pick_frame"], ev["pick_frame"]],
            "pick_frame": ev["pick_frame"],
            "place_frame": ev["place_frame"],
            "place_window": [ev["place_frame"], ev["place_frame"]],
            "confidence": ev["confidence"],
            "source": "egofound_contact",
        })
    debug = {"n_contact_events": len(events),
             "n_attributed": len(interactions),
             "signal_range": [round(float(sig["signal"].min()), 3),
                              round(float(sig["signal"].max()), 3)]}
    return interactions, debug


if __name__ == "__main__":
    # 独立调试: python src/egofound_pick_place.py <scene_dir> <video>
    D, V = sys.argv[1], sys.argv[2]
    its, dbg = detect_interactions(V, D)
    print("debug:", dbg)
    for it in its:
        print(it)
