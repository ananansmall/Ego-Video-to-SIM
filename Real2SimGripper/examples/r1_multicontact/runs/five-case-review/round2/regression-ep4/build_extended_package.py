#!/usr/bin/env python3
"""ep4 长尾组包：把旧 package 的末行命令重复 append N 行构造放置长尾。

模式沿用 7 号历史 extend_settle.py（examples/pickplace7-mobile-grasp/extend_settle.py）：
不改 replay_multicontact.py，只把 pair 末行 hold 住重复；src_frames 以 +1 连续
延长（F841..）。replay_multicontact.py:124-125 要求 src_frames 连续（np.diff 全 1），
因此不能原地重复末行帧号。

- 末行命令 = 开爪后撤手完成态（F840）：手型开、底盘/臂目标不动 → 长尾期间机器人
  hold，物体在支撑上独立演化（脱手后独立承重段）。
- 原片结束位置 = F840（trace row309）；append 行 F841.. 为「原片结束后的续跑」，单独统计。
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

OLD_PKG = Path("examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", type=Path, default=OLD_PKG)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extend-rows", type=int, default=17)
    p.add_argument("--rebuild-geometry-from", type=Path, default=None,
                   help="若给出，用该 geometry.json 作为基础并把旧 package 的权重键补齐")
    a = p.parse_args()
    out = a.out
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output {out}")
    shutil.copytree(a.package, out)
    npz_path = out / "paired_targets.npz"
    with np.load(npz_path) as f:
        targets = dict(f)
    frames = targets["src_frames"].astype(int)
    n = len(frames)
    k = a.extend_rows
    tail_frames = frames[-1] + 1 + np.arange(k, dtype=frames.dtype)
    for key in list(targets.keys()):
        v = targets[key]
        if getattr(v, "ndim", 0) and v.shape[0] == n:
            targets[key] = np.concatenate([v, np.repeat(v[-1:], k, axis=0)])
    targets["src_frames"] = np.concatenate([frames, tail_frames])
    np.savez_compressed(npz_path, **targets)
    # 校验
    with np.load(npz_path) as f:
        sf = f["src_frames"].astype(int)
        assert len(sf) == n + k and np.all(np.diff(sf) == 1), "extended frames not contiguous"
        for key in f.files:
            v = f[key]
            if getattr(v, "ndim", 0) and v.shape[0] not in (n + k,):
                raise SystemExit(f"key {key} has shape {v.shape}, expected first dim {n+k}")
    print(f"extended package at {out}: {n}+{k}={n+k} rows, src {sf[0]}..{sf[-1]}")
    if a.rebuild_geometry_from is not None:
        base = json.loads(Path(a.rebuild_geometry_from).read_text())
        old = json.loads((a.package / "geometry.json").read_text())
        for key in ("base_reference_weight", "ik_orientation_weight"):
            if key in old and key not in base:
                base[key] = old[key]
        (out / "geometry.json").write_text(json.dumps(base, indent=2) + "\n")
        print("geometry rebuilt from", a.rebuild_geometry_from,
              "with weight keys:", base.get("base_reference_weight"), base.get("ik_orientation_weight"))


if __name__ == "__main__":
    main()
