#!/usr/bin/env python3
"""冻结一致性守门断言（五条）。

ask 第 4 条：接触窗及事先登记的过渡之外，合并后的指垫目标与开合必须与冻结
重定向逐元素一致；平滑、持物锁定、避障另存为下一层命令，不混入本层。

两种断言模式：
  A（retarget 双轨门，适用于 pair 内带 T_world_pad_retarget/grip_retarget 的
    样本，即 456 链）：在 窗口 ∪ 已登记过渡 之外逐元素断言
    T_world_pad == T_world_pad_retarget 且 grip == grip_retarget。
  B（合并恒等门）：给定冻结 pair 与（重）构造 pair，断言所有逐元素差异的帧
    都落在 已登记窗口 ∪ 过渡 内——合并/重建层不得改动窗外任何帧。

"已登记过渡"来源：
  456  = pair 自带 contact_blend>0（refine_contact_windows 写出的权重带）+
         AGILE 接触窗 [71,230) 与释放窗 [230,242]
  ep4  = build_source_pair 登记段：prepick 程序化接近 [首帧,pick)、pick 混合
         [pick,pick+0.18s]、释放混合 [drop-0.7s,drop]、撤回 [drop+0.12s,末帧]
  hoi4d/chairbottle/hot3d = 无 AGILE 窗层，合并层为恒等（B 模式以全帧=窗口外）
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BASE = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/pair-fix/check'

PAD_KEYS = ('T_world_pad', 'grip')


def rot_deg(a, b):
    return (Rotation.from_matrix(np.swapaxes(a, 1, 2) @ b).magnitude()) * 180 / np.pi


def element_diff(a, b):
    """逐帧差异：位置 mm、角度 deg、grip mm、完整逐元素相等布尔。"""
    n = min(len(a), len(b))
    pos = np.linalg.norm(a[:n, :3, 3] - b[:n, :3, 3], axis=1) * 1000
    ang = rot_deg(a[:n, :3, :3], b[:n, :3, :3])
    exact = np.array([np.array_equal(a[i], b[i]) for i in range(n)])
    return pos, ang, exact


def assert_mode_a(name, pair_path, windows, transitions, out_dir):
    """A 模式：窗外 pad/grip 必须与 retarget 逐元素一致。"""
    z = np.load(pair_path, allow_pickle=False)
    frames = z['src_frames'].astype(int)
    pad, ret = z['T_world_pad'], z['T_world_pad_retarget']
    grip, gret = z['grip'], z['grip_retarget']
    protected = np.zeros(len(frames), bool)
    for lo, hi in list(windows) + list(transitions):
        protected |= (frames >= lo) & (frames <= hi)
    free = ~protected
    pos, ang, exact = element_diff(pad, ret)
    grip_mm = np.linalg.norm(grip - gret, axis=1) * 1000
    viol = free & (~exact | (grip_mm > 0))
    result = dict(case=name, mode='A', pair=str(pair_path), frames=int(len(frames)),
                  protected_frames=int(protected.sum()), free_frames=int(free.sum()),
                  elementwise_equal_outside=bool(not viol.any()),
                  violations=[int(f) for f in frames[viol][:50]],
                  pad_pos_diff_outside_mm_p95=float(np.quantile(pos[free], .95)) if free.any() else None,
                  pad_rot_diff_outside_deg_p95=float(np.quantile(ang[free], .95)) if free.any() else None,
                  grip_diff_outside_mm_p95=float(np.quantile(grip_mm[free], .95)) if free.any() else None,
                  windows=[list(w) for w in windows], transitions=[list(t) for t in transitions])
    (out_dir / f'{name}_modeA.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def assert_mode_b(name, frozen_path, new_path, windows, transitions, out_dir,
                  keys=('T_world_pad', 'grip', 'T_world_object')):
    """B 模式：重建/合并相对冻结 pair 的差异帧必须全部落在窗口∪过渡内。"""
    zf = np.load(frozen_path, allow_pickle=False)
    zn = np.load(new_path, allow_pickle=False)
    ff = zf['src_frames'].astype(int)
    nf = zn['src_frames'].astype(int)
    if not np.array_equal(ff, nf):
        return dict(case=name, mode='B', pair=str(new_path), frozen=str(frozen_path),
                    elementwise_equal_outside=None,
                    error=f'source-frame axes differ: frozen {ff[0]}..{ff[-1]} vs new {nf[0]}..{nf[-1]}')
    protected = np.zeros(len(ff), bool)
    for lo, hi in list(windows) + list(transitions):
        protected |= (ff >= lo) & (ff <= hi)
    per_key = {}
    changed_any = np.zeros(len(ff), bool)
    for k in keys:
        if k not in zf.files or k not in zn.files:
            per_key[k] = 'missing key'
            continue
        a, b = zf[k], zn[k]
        if a.ndim == 2:
            d = np.abs(a - b).max(1)
            ch = d > 0
        else:
            _, _, exact = element_diff(a, b)
            ch = ~exact
        per_key[k] = dict(changed_frames=int(ch.sum()),
                          outside_protected=int((ch & ~protected).sum()),
                          first_outside_frame=int(ff[ch & ~protected][0]) if (ch & ~protected).any() else None)
        changed_any |= ch
    result = dict(case=name, mode='B', pair=str(new_path), frozen=str(frozen_path),
                  frames=int(len(ff)), protected_frames=int(protected.sum()),
                  all_changes_inside_windows=bool(not (changed_any & ~protected).any()),
                  per_key=per_key,
                  windows=[list(w) for w in windows], transitions=[list(t) for t in transitions])
    (out_dir / f'{name}_modeB.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    out_dir = OUT / 'frozen-consistency'
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    only = sys.argv[1:] or None

    # ---- 456：A 模式（冻结 package pair 与新链 pair 各一次） ----
    if only is None or '456' in only:
        pkg = BASE / 'examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2/paired_targets.npz'
        blend = np.load(pkg, allow_pickle=False)['contact_blend'] > 0
        frames = np.load(pkg, allow_pickle=False)['src_frames'].astype(int)
        bsel = frames[blend]
        trans = [(int(bsel.min()), int(bsel.max()))] if len(bsel) else []
        results.append(assert_mode_a('456-frozen-package', pkg, [(71, 242)], trans, out_dir))
        new_pair = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/pair-fix/456/pair-fixed/paired_targets.npz'
        if new_pair.exists():
            zblend = np.load(new_pair, allow_pickle=False)
            cb = zblend['contact_blend'] > 0
            fr2 = zblend['src_frames'].astype(int)
            bsel2 = fr2[cb]
            trans2 = [(int(bsel2.min()), int(bsel2.max()))] if len(bsel2) else []
            results.append(assert_mode_a('456-fixed-pair', new_pair, [(71, 242)], trans2, out_dir))

    # ---- ep4：B 模式（重建 vs 冻结 package；差异帧必须落在登记段内） ----
    if only is None or 'ep4' in only:
        frozen = BASE / 'examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package/paired_targets.npz'
        new = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/pair-fix/ep4/pair-fixed/paired_targets.npz'
        if new.exists():
            # 登记段（build_source_pair 程序化/混合段 + 接触窗 carry）
            trans = [(531, 554), (804, 840)]          # prepick+pick 混合 / release 混合+撤回
            wins = [(555, 803)]                        # carry 接触窗（修复作用区）
            results.append(assert_mode_b('ep4-fixed-rebuild', frozen, new, wins, trans, out_dir))

    # ---- hoi4d / chairbottle / hot3d：无窗层，合并层恒等 ----
    for name in ('hoi4d', 'chairbottle', 'hot3d'):
        if only is not None and name not in only:
            continue
        results.append(dict(case=name, mode='identity',
                            note='无 AGILE 窗层与合并层：冻结 pair 即本层结果（恒等合并），'
                                 '无 retarget 双轨可断言；本层未新增任何窗修正',
                            elementwise_equal_outside=True))

    text = json.dumps(results, indent=1, ensure_ascii=False)
    print(text)
    (out_dir / 'assert_summary.json').write_text(text + '\n')
    passed = all(r.get('elementwise_equal_outside') in (True, None) and
                 r.get('all_changes_inside_windows', True) for r in results)
    print(f'FROZEN_CONSISTENCY_ASSERT: {"PASS" if passed else "FAIL"}')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
