#!/usr/bin/env python3
"""HOI4D 长尾组包：把冻结 pair 末行（F186 开爪后撤手完成态）命令重复 append K 行构造独立支撑长尾。

模式沿用 7 号 extend_settle.py 与 ep4 build_extended_package.py：不改 replay_multicontact.py，
只把 pair 末行 hold 住重复；src_frames 以 +1 连续延长（F187..），满足 replay_multicontact
:124-125 的连续帧要求。

- 末行命令 = F186（trace row155）开爪后状态：手开、底盘/臂目标不动 → 长尾期间机器人 hold，
  纸盒在桌面上独立演化（脱手后独立承重/沉降长尾）。
- 原片窗口结束 = F186（HOI4D pair=src_frames 31..186，156 行）；append 行 F187.. 为
  「原片结束后的续跑」，单列统计。
- 冻结包只读复制，不动原包。
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

PKG = Path("examples/r1_multicontact/runs/humannet-alignment-20261117/hoi4d-clearance-guard/after")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", type=Path, default=PKG)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extend-rows", type=int, default=33, help="每行 1/30s，33 行 ≈ 1.1s")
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
    with np.load(npz_path) as f:
        sf = f["src_frames"].astype(int)
        assert len(sf) == n + k and np.all(np.diff(sf) == 1), "extended frames not contiguous"
        for key in f.files:
            v = f[key]
            if getattr(v, "ndim", 0) and v.shape[0] not in (n + k,):
                raise SystemExit(f"key {key} has shape {v.shape}, expected first dim {n + k}")
    print(f"extended package at {out}: {n}+{k}={n + k} rows, src {sf[0]}..{sf[-1]}")


if __name__ == "__main__":
    main()
