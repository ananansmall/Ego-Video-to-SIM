#!/usr/bin/env python3
"""hawor_to_traj.py —— 把 HaWoR 的输出转成 Real2SimGripper 管线要的轨迹 npz。

HaWoR 跑完后产出（以 /cto_studio/linzhengan/3d_ws/456483158 为例）:
    cam_space/1/0_299.json     相机系手部结果（init_root_orient / 关节 / 顶点）
    world_space_res.pth        SLAM 世界系结果（通常已经是世界系关节）
    SLAM/                      相机位姿（c2w）
    vis_0_299/aitviewer/       可视化视频

本脚本输出（与 traj_data_min/hawor/7a/reconstruction/mano_ras_reconstruction_0_113.npz 同格式）:
    joints_ras_world_left   (N, 21, 3)   左手 21 关节（含腕）
    joints_ras_world_right  (N, 21, 3)   右手
    verts_ras_world_left    (N, 778, 3)  MANO 顶点（若有）
    valid_left / valid      (N,) bool    该帧左手是否有效
    valid_right             (N,) bool
    fx, fy, cx, cy                     内参（HaWoR 用的 img_focal 推得）
    n_frames

用法:
    python hawor_to_traj.py --dir /cto_studio/linzhengan/3d_ws/456483158 \
                            --out /cto_studio/linzhengan/3d_ws/traj_data_min/hawor/456483158/reconstruction \
                            --focal 25000 --wh 720,1280
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np


# ---------------------------------------------------------------- 读取 HaWoR 产出
def _load_pth(path):
    """读 world_space_res.pth。优先 torch.load, 退回 pickle。"""
    if not os.path.exists(path):
        return None
    try:
        import torch
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        pass
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"[warn] 无法读取 {path}: {e}")
        return None


def _find_joints(obj, keys):
    """在嵌套 dict/list 里递归找第一个命中的 key。"""
    if isinstance(obj, dict):
        for k in keys:
            if k in obj:
                return obj[k]
        for v in obj.values():
            r = _find_joints(v, keys)
            if r is not None:
                return r
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            r = _find_joints(v, keys)
            if r is not None:
                return r
    return None


def _to_np(a):
    try:
        import torch
        if isinstance(a, torch.Tensor):
            return a.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(a)


def extract(hawor_dir, focal, wh):
    """从 HaWoR 产出里抽左右手关节(N,21,3)。"""
    ws = os.path.join(hawor_dir, "world_space_res.pth")
    obj = _load_pth(ws)
    left = right = None
    if obj is not None:
        left = _find_joints(obj, ["joints_left", "left_joints", "joints.Left",
                                  "left.joints", "Left.joints", "joints_left_hand"])
        right = _find_joints(obj, ["joints_right", "right_joints", "joints.Right",
                                   "right.joints", "Right.joints", "joints_right_hand"])
    # 退化: 只有 cam_space json（且没有 SLAM 位姿可用）时，退回相机系
    cam_left = cam_right = None
    if left is None or right is None:
        js = sorted(glob.glob(os.path.join(hawor_dir, "cam_space", "*", "*.json")))
        if js:
            with open(js[0]) as f:
                d = json.load(f)
            for k in ("joints_left", "left", "hands"):
                if k in d:
                    v = d[k]
                    if isinstance(v, dict):
                        cam_left = _to_np(v.get("joints", v.get("Left")))
                    else:
                        cam_left = _to_np(v)
                    break
    out = {}
    if left is not None:
        out["left"] = _to_np(left)
    elif cam_left is not None:
        out["left"] = cam_left
    if right is not None:
        out["right"] = _to_np(right)
    elif cam_right is not None:
        out["right"] = cam_right
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="HaWoR 输出目录")
    ap.add_argument("--out", required=True, help="输出 npz 路径")
    ap.add_argument("--focal", type=float, default=25000.0)
    ap.add_argument("--wh", default="720,1280", help="宽,高")
    a = ap.parse_args()

    W, H = [int(x) for x in a.wh.split(",")]
    hands = extract(a.dir, a.focal, (W, H))
    if not hands:
        print("[ERR] 没抽到手部关节。请检查 world_space_res.pth 的键名，"
              "把命中键加到 extract() 的 keys 列表里。")
        sys.exit(1)

    res = {}
    for side, arr in hands.items():
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 2:                      # (N*21, 3) -> (N, 21, 3)
            arr = arr.reshape(-1, 21, 3)
        if arr.shape[1] != 21:
            print(f"[warn] {side} 关节数是 {arr.shape[1]} 不是 21, 原样保存")
        res[f"joints_ras_world_{side}"] = arr
        res[f"valid_{side}"] = np.ones(len(arr), dtype=bool)

    n = len(next(iter(res.values())))
    # 兼容旧管线: valid 就是 valid_left 的别名
    if "valid_left" in res:
        res["valid"] = res["valid_left"]
    # 内参: HaWoR 用单焦距约定 fx=fy=focal, 主点在画面中心
    res["fx"] = np.float32(a.focal)
    res["fy"] = np.float32(a.focal)
    res["cx"] = np.float32(W / 2.0)
    res["cy"] = np.float32(H / 2.0)
    res["n_frames"] = np.int32(n)
    res["img_wh"] = np.array([W, H], dtype=np.int32)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, **res)
    print(f"[ok] 写出 {a.out}")
    for k, v in res.items():
        print(f"   {k:28s} {np.asarray(v).shape}")


if __name__ == "__main__":
    main()
