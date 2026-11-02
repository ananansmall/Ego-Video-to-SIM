"""资产复用: 新跑缺失/退化的类别, 从历史运行导入同类别资产。

为什么需要: SAM3 分割非确定 (实测微信耳机盒 0/3 次漏切)、SAM3D 尺度漂移
(pillow 3.82×) —— 逻辑侧已无法根治, 但历史运行里往往有同物体的成功资产。
这正是"有原来的资产就用"的正式化: 缺什么, 从历史跑里找什么, 导入并报告。

流程:
  1. 期望类别 = curated json 的类别集; 实际 = 目标 pkl 的类别集 → 缺失集
  2. 扫描历史运行的 all_instances.pkl, 找缺失类别的实例
     (过滤: 薄壳、过大、过小、planar_flags 标记的退化资产)
  3. 导入: 世界坐标网格 + T=identity, 放在场景中心的地面上
     (位置为近似值 —— 无配准依据, 报告明确标注)
  4. 报告落盘 asset_reuse_report.json

用法:
  python tools/asset_reuse.py --target output_v3/wx-final \
      --expected scene_jsons/wx3.json --history output_v2 output_v3 [--apply]
"""
import argparse, json, os, pickle, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from tools.orientation_judge import SCALE_PRIOR

MIN_VERTS = 500          # 资产至少要有这么多顶点 (过滤空壳)
MIN_EXT = 0.03           # 最小尺寸 (米) —— 更小的多半是碎片
MAX_EXT = 2.5            # 最大尺寸 —— 更大的多半是墙/背景误建

# 捐赠者键名别名: VLM 对同一物体的命名会漂 (实测 s4rel2 把耳机盒叫 "button"),
# 期望类别按此表扩展匹配历史 pkl 的键。
ALIASES = {
    "earbud case": ["button", "earbuds", "earbud"],
    "cell phone": ["phone", "mobile phone"],
}


def _wb(info):
    m = info["original_mesh"].copy()
    m.apply_transform(np.asarray(info["T"], float))
    return m.bounds


def _is_flimsy(m):
    """薄壳: 大面积无厚度 (SAM3 把柜面切成独立平面实例)。"""
    e = m.bounds[1] - m.bounds[0]
    return float(e.min()) / max(float(e.max()), 1e-9) < 0.08 and float(e.max()) > 0.25


def _asset_score(m):
    """资产质量分: 顶点数 × 非薄片加成。越大越可信。"""
    n = len(m.vertices)
    e = m.bounds[1] - m.bounds[0]
    ratio = float(e.min()) / max(float(e.max()), 1e-9)
    bonus = 2.0 if ratio > 0.15 else 1.0
    return n * bonus


def scan_history(history_dirs, categories):
    """扫描历史运行的 pkl, 收集 {类别: [(来源, 实例, 质量分), ...]}。

    键名按 ALIASES 扩展: 期望 "earbud case" 也收 "button" 等捐赠者键。
    """
    want = {}
    for c in categories:
        want[c] = {c} | set(ALIASES.get(c, []))
    found = {}
    for base in history_dirs:
        if not os.path.isdir(base):
            continue
        for d in sorted(os.listdir(base)):
            pkl = os.path.join(base, d, "all_instances.pkl")
            if not os.path.isfile(pkl) or d.startswith("_"):
                continue
            try:
                blob = pickle.load(open(pkl, "rb"))
                inst = blob["all_instances"] if isinstance(blob, dict) and \
                    isinstance(blob.get("all_instances"), dict) else blob
            except Exception:
                continue
            for cat, lst in inst.items():
                tgt = next((t for t, names in want.items() if cat in names), None)
                if tgt is None:
                    continue
                for x in lst:
                    m = x["original_mesh"]
                    if len(m.vertices) < MIN_VERTS:
                        continue
                    e = m.bounds[1] - m.bounds[0]
                    mx = float(e.max())
                    if mx < MIN_EXT or mx > MAX_EXT:
                        continue
                    if _is_flimsy(m):
                        continue
                    found.setdefault(tgt, []).append({
                        "source_run": d, "source_dir": os.path.join(base, d),
                        "donor_key": cat,
                        "mesh": m, "verts": len(m.vertices),
                        "max_ext": round(mx, 3),
                        "score": _asset_score(m),
                    })
    return found


def import_missing(target_dir, expected_json=None, history_dirs=None, apply=False,
                   replace_degraded=False):
    """expected_json=None 时退化为"只做退化替换": 期望类别 = 当前场景已有
    类别 (没有 curated json 的视频也有权享受倒置实例的自动替换)。"""
    blob = pickle.load(open(os.path.join(target_dir, "all_instances.pkl"), "rb"))
    wrapped = isinstance(blob, dict) and isinstance(blob.get("all_instances"), dict)
    inst = blob["all_instances"] if wrapped else blob
    if expected_json is not None:
        expected = json.load(open(expected_json))
    else:
        expected = {c: "" for c in inst.keys()}
    history_dirs = history_dirs or ["output_v2", "output_v3"]
    have = set(inst.keys())
    missing = [c for c in expected if c not in have]
    removed_centroids = {}   # cat -> 移除的退化实例质心 xy (新资产优先放回原位)
    report = {"target": target_dir, "missing_classes": missing, "imported": [],
              "removed": []}
    if replace_degraded:
        # 退化替换: 体检判 "倒置" (几何不可用, 实测 wxD-run1/2/3 椅子同一
        # 压扁资产) → 移除, 类别计入缺失, 新资产放回原 xy。
        from tools.verify_instances import verify_scene
        try:
            vrep = verify_scene(target_dir)
        except Exception:
            vrep = None
        removals = {}
        for row in (vrep or {}).get("instances", []):
            if row.get("ok", True) or not any("倒置" in f for f in row["flags"]):
                continue
            cat2, idx = row["instance"].rsplit("_", 1)
            removals.setdefault(cat2, []).append((int(idx), row["flags"]))
        for cat2, items in removals.items():
            for idx, fl in sorted(items, reverse=True):
                if cat2 not in inst or idx >= len(inst[cat2]):
                    continue
                x = inst[cat2].pop(idx)
                mm = x["original_mesh"].copy()
                mm.apply_transform(np.asarray(x["T"], float))
                bb = mm.bounds
                removed_centroids[cat2] = (float((bb[0][0]+bb[1][0])/2),
                                           float((bb[0][1]+bb[1][1])/2))
                report["removed"].append({"instance": f"{cat2}_{idx}", "flags": fl})
                print(f"  ⚠️ 移除退化实例 {cat2}_{idx} ({','.join(fl)})")
            if not inst.get(cat2):
                inst.pop(cat2, None)
            if cat2 in expected and cat2 not in missing:
                missing.append(cat2)
    if not missing:
        print(f"  无缺失类别, 无需导入")
        if apply and wrapped:
            blob["all_instances"] = inst
            pickle.dump(blob, open(os.path.join(target_dir, "all_instances.pkl"), "wb"))
        # 无缺失也要落 report: 审计需要能证明"检查跑过且结论是无须导入",
        # 否则管线内钩子触发与否在产物层面无从考证 (实测 box-v06, 2026-11-03)
        if apply:
            json.dump(report, open(os.path.join(target_dir, "asset_reuse_report.json"),
                                   "w"), ensure_ascii=False, indent=1, default=str)
        return report
    print(f"  缺失类别: {missing}")
    donors = scan_history(history_dirs, set(missing))
    for cat in missing:
        cands = donors.get(cat, [])
        if not cands:
            print(f"  {cat}: 历史运行中无可用资产")
            continue
        best = max(cands, key=lambda c: c["score"])
        m = best["mesh"]
        # 类别先验缩放: 历史资产可能带尺度漂移 (实测 151 碗 1m), 偏离先验
        # >2.5x 时缩到先验, 避免导入后尺寸离谱。
        # 键归一化: 表用下划线 (earbud_case), curated json 用空格 (earbud case)
        prior = SCALE_PRIOR.get(cat) or \
            SCALE_PRIOR.get(cat.replace(" ", "_").lower()) or \
            SCALE_PRIOR.get(cat.replace("_", " ").lower())
        if prior:
            mx = float(np.max(m.bounds[1] - m.bounds[0]))
            if mx > 2.5 * prior or mx < 0.4 * prior:
                s = prior / mx
                m = m.copy()
                cc = m.vertices.mean(0)
                m.vertices = cc + s * (m.vertices - cc)
                print(f"  {cat}: 尺度 {mx:.2f}m 偏离先验 {prior}m → 缩放到 {prior}m (x{s:.2f})")
        # 放置 v2: 按 curated 关系选落点。
        #   "supported by other objects" → 先找合适的支撑面 (桌面/床面) 吸附,
        #     顶面高度用中心区顶点 z 的 90 分位 (防床头/把手抬高, 同 PC1 修正思路);
        #   找不到可吸附面 → 贴地螺旋外扩找零重叠落点。
        # (v1 盲放场景中心地面, 实测 002 碗压床 74% —— 导入物必须避让存量资产)
        allb, allnames = [], []
        for c2, lst2 in inst.items():
            for i2, x in enumerate(lst2):
                m2 = x["original_mesh"].copy()
                m2.apply_transform(np.asarray(x["T"], float))
                allb.append((m2.bounds, m2))
                allnames.append(f"{c2}_{i2}")
        scx = float(np.mean([(b[0][0]+b[1][0])/2 for b, _ in allb]))
        scy = float(np.mean([(b[0][1]+b[1][1])/2 for b, _ in allb]))
        c = m.vertices.mean(0)
        base = m.copy()
        base.apply_translation([0 - c[0], 0 - c[1], -float(m.bounds[0][2])])
        bb = base.bounds
        hw, hd = (bb[1][0]-bb[0][0])/2, (bb[1][1]-bb[0][1])/2

        def _overlap(px, py, zlo, zhi, skip=None):
            """与存量 AABB 的最大交集体积比 (相对导入物); skip 支撑体自身。"""
            worst = 0.0
            vol = max((bb[1][0]-bb[0][0])*(bb[1][1]-bb[0][1])*(zhi-zlo), 1e-9)
            for k, (ob, _) in enumerate(allb):
                if skip is not None and k == skip:
                    continue
                ix = min(bb[1][0]+px, ob[1][0]) - max(bb[0][0]+px, ob[0][0])
                iy = min(bb[1][1]+py, ob[1][1]) - max(bb[0][1]+py, ob[0][1])
                iz = min(zhi, ob[1][2]) - max(zlo, ob[0][2])
                if ix > 0 and iy > 0 and iz > 0:
                    worst = max(worst, ix*iy*iz / vol)
            return worst

        placed = None
        sup_name = None
        rel = str(expected.get(cat, "")).lower()
        if "floor" not in rel:
            # 支撑面候选: 顶面高度合理、顶面足够放下导入物, 按面积降序
            cands = []
            for k, (ob, m2) in enumerate(allb):
                top = ob[1][2]
                if top < 0.2 or top > 1.6:
                    continue
                if (ob[1][0]-ob[0][0]) < 2*hw or (ob[1][1]-ob[0][1]) < 2*hd:
                    continue
                cands.append(((ob[1][0]-ob[0][0])*(ob[1][1]-ob[0][1]), k, ob, m2))
            cands.sort(key=lambda t: -t[0])
            for _, k, ob, m2 in cands:
                # 局部顶面: 中心 60% 区域、贴近 AABB 顶的顶点 z 的 90 分位
                # (防床头/把手把 AABB 顶抬高, 同 PC1 支撑面修正思路)
                cx, cy = (ob[0][0]+ob[1][0])/2, (ob[0][1]+ob[1][1])/2
                vv = m2.vertices
                sel = (np.abs(vv[:, 0]-cx) < 0.3*(ob[1][0]-ob[0][0])) & \
                      (np.abs(vv[:, 1]-cy) < 0.3*(ob[1][1]-ob[0][1])) & \
                      (vv[:, 2] > ob[1][2] - 0.15)
                if sel.sum() < 50:
                    continue
                ztop = float(np.percentile(vv[sel][:, 2], 90))
                # 支撑面中心, 再绕中心 ±0.15/0.3 偏移找零重叠
                for dx, dy in [(0, 0), (0.15, 0), (-0.15, 0), (0, 0.15), (0, -0.15),
                               (0.3, 0), (-0.3, 0), (0, 0.3), (0, -0.3)]:
                    px, py = cx+dx, cy+dy
                    ov = _overlap(px, py, ztop, ztop + (bb[1][2]-bb[0][2]), skip=k)
                    if ov == 0:
                        placed = (px, py, ztop)
                        sup_name = allnames[k]
                        break
                if placed:
                    break
        if placed:
            px, py, z0 = placed
            m = base.copy()
            m.apply_translation([px, py, z0])
            print(f"  {cat}: 吸附支撑面 z={ztop:.2f} @ ({px:.2f},{py:.2f})")
        else:
            # 贴地: 替换模式优先放回退化实例的原 xy (位置来自跟踪, 与资产质量无关)
            if cat in removed_centroids:
                start = removed_centroids[cat]
            else:
                start = (0.0, 0.0)
            best_pos, best_ov = start, _overlap(start[0], start[1], bb[0][2], bb[1][2])
            if best_ov > 0:
                # 螺旋外扩: r 从 0.2 到 2m, 每圈 12 个方向, 找第一个零相交
                for r in np.arange(0.2, 2.01, 0.2):
                    ang = np.linspace(0, 2*np.pi, 12, endpoint=False)
                    for a in ang:
                        px, py = start[0] + r*np.cos(a), start[1] + r*np.sin(a)
                        ov = _overlap(px, py, bb[0][2], bb[1][2])
                        if ov < best_ov:
                            best_pos, best_ov = (px, py), ov
                        if ov == 0:
                            break
                    if best_ov == 0:
                        break
            px, py = best_pos
            m = base.copy()
            m.apply_translation([px, py, 0.0])
            if best_ov > 0:
                print(f"  {cat}: 无零重叠落点, 最小重叠 {best_ov*100:.0f}% @ ({px:.2f},{py:.2f})")
        inst.setdefault(cat, []).append({"original_mesh": m, "T": np.eye(4)})
        # 关系回写: 导入物按实际落点更新 final_relations (过期表会让体检误报悬空)
        rel_path = os.path.join(target_dir, "final_relations.json")
        rels = json.load(open(rel_path)) if os.path.isfile(rel_path) else {}
        _inst_name = f"{cat}_{len(inst[cat])-1}"
        rels[_inst_name] = \
            f"supported by {sup_name}" if sup_name else "supported by floor"
        json.dump(rels, open(rel_path, "w"), ensure_ascii=False, indent=1)
        entry = {"category": cat, "source_run": best["source_run"],
                 "verts": best["verts"], "max_ext": best["max_ext"],
                 "instance_name": _inst_name,
                 "placed_xy": [round(px, 3), round(py, 3)],
                 "relation": rels[_inst_name],
                 "note": "位置为避让搜索的近似值, 需人工/交互修正"}
        report["imported"].append(entry)
        print(f"  ✂️ 导入 {cat} (来自 {best['source_run']}, "
              f"{best['verts']} 顶点) → 落点 ({px:.2f},{py:.2f}) [{rels[f'{cat}_{len(inst[cat])-1}']}]")
    if apply:
        if wrapped:
            blob["all_instances"] = inst
        pickle.dump(blob, open(os.path.join(target_dir, "all_instances.pkl"), "wb"))
        json.dump(report, open(os.path.join(target_dir, "asset_reuse_report.json"), "w"),
                  ensure_ascii=False, indent=1, default=str)
        from mainv3 import save_final_glb
        save_final_glb(inst, target_dir, filename="final_scene_stage5.glb")
        print("  已写回 pkl + GLB")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--expected", default=None, help="curated json (类别期望表; 缺省=只做退化替换)")
    ap.add_argument("--history", nargs="+", default=None)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--replace-degraded", action="store_true",
                    help="体检判倒置的实例视为退化, 移除后从历史导入替换")
    a = ap.parse_args()
    r = import_missing(a.target, a.expected, a.history, apply=a.apply,
                       replace_degraded=a.replace_degraded)
    print(json.dumps(r.get("missing_classes", []), ensure_ascii=False))
