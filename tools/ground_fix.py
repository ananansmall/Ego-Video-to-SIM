"""重力可见化 + 退化桌面修复 (Stage 5 出口标准步骤)。

1. 桌腿合成: "table" 类实例若是薄板 (高<0.15m 且宽>0.5m) —— 手持俯拍视频
   里桌腿几乎不进画面, 点云只有桌面 (实测 wxD: is_planar_pointcloud 判平面
   后只剩 5cm 薄板贴地) —— 按 0.75m 类别先验合成 4 条腿并抬升桌面。
2. 支撑物跟随: relations 里 "supported by table_i" 的实例随桌面抬升 Δh,
   保持贴合。
3. 地板基准面: 全实例联合包围盒 + 2.4m 边距的薄板, 让重力参考可见
   (此前最终 GLB 只有物体实例, 无地板, 场景像漂在白空间)。

用法 (mainv3 Stage 5 出口自动调用):
    from tools.ground_fix import add_ground_and_legs
    all_instances, ground_report = add_ground_and_legs(all_instances, refined_relations)
"""
import numpy as np

verbose_flag = [True]   # 模块级 verbose 开关 (供 _scale_prior_fallback 打印)

LEG_HEIGHT = 0.75       # 桌类先验高度
LEG_THICK = 0.07
LEG_INSET = 0.07
SLAB_MAX_H = 0.15       # 薄板判定阈值
SLAB_MIN_W = 0.5
FLOOR_MARGIN = 2.4

# 小物体类别尺度先验 (最大边, 米)。仅当实例尺度偏离先验 >2.5 倍或 <0.4 倍时
# 才回退 —— 极端偏差才动 (rescale guard 拒绝后 k=1 原样保留, 实测 scissors
# 0.09m / pillow 0.16m), 正常尺度绝不碰。
SCALE_PRIOR_EXIT = {
    "plier": 0.22, "screwdriver": 0.22, "scissors": 0.20, "tray": 0.40,
    "pillow": 0.55, "knife": 0.25, "fork": 0.20, "spoon": 0.18,
    "cup": 0.12, "mug": 0.12, "bowl": 0.18, "plate": 0.26, "laptop": 0.40,
    "phone": 0.17, "cellphone": 0.17, "remote": 0.20, "remote_control": 0.20,
    "book": 0.25, "bottle": 0.25, "hammer": 0.33, "watch": 0.05,
    "glasses": 0.15, "earbud_case": 0.06, "mouse": 0.12,
    "keyboard": 0.45, "can": 0.12, "wallet": 0.12, "tape": 0.10, "marker": 0.15,
}
SCALE_DEV_HI, SCALE_DEV_LO = 2.5, 0.4


def _wb(info):
    import trimesh
    m = info["original_mesh"].copy()
    m.apply_transform(np.asarray(info["T"], float))
    return m.bounds


def _world_mesh(info):
    m = info["original_mesh"].copy()
    m.apply_transform(np.asarray(info["T"], float))
    return m


def _synth_legs(info, *, observed_top=None):
    """薄板桌面 → 加 4 腿并抬到 LEG_HEIGHT。返回 (新 info, 旧顶面, 新顶面) 或 None。"""
    import trimesh
    m = _world_mesh(info)
    b = m.bounds
    w, d, h = float(b[1][0] - b[0][0]), float(b[1][1] - b[0][1]), float(b[1][2] - b[0][2])
    if observed_top is None and (h >= SLAB_MAX_H or min(w, d) < SLAB_MIN_W):
        return None
    top_old = float(b[1][2])
    new_top = LEG_HEIGHT if observed_top is None else float(observed_top)
    if new_top <= h:
        return None
    thick = LEG_THICK if observed_top is None else min(w,d)*.085
    inset = LEG_INSET if observed_top is None else min(w,d)*.12
    cx, cy = (b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2
    slab = m.copy()
    slab.apply_translation([0, 0, new_top - top_old])       # 抬升桌面
    parts = [slab]
    hx = w / 2 - inset - thick / 2
    hy = d / 2 - inset - thick / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            leg = trimesh.creation.box(extents=[thick, thick, new_top - h])
            leg.apply_translation([cx + sx * hx, cy + sy * hy, (new_top - h) / 2])
            if observed_top is not None and slab.visual.kind == "vertex":
                leg.visual.vertex_colors = np.median(slab.visual.vertex_colors,axis=0).astype(np.uint8)
            parts.append(leg)
    merged = trimesh.util.concatenate(parts)
    return {"original_mesh": merged, "T": np.eye(4)}, top_old, new_top


def _up_z(info):
    return float((np.asarray(info["T"])[:3, :3] @ np.array([0, 1, 0.0]))[2])


def _scale_prior_fallback(info, category, report):
    """尺度先验回退: 小物体尺度偏离先验 >2.5x 或 <0.4x 时缩放到先验。

    只覆盖 SCALE_PRIOR_EXIT 里的"尺寸稳定"小物体类; 家具类(桌/椅/床)尺寸
    变化大, 不做先验回退。"""
    prior = SCALE_PRIOR_EXIT.get(category.lower().replace(" ", "_"))
    if not prior:
        return False
    m = _world_mesh(info)
    mx = float(np.max(m.bounds[1] - m.bounds[0]))
    if mx <= 1e-6:
        return False
    if not (mx > SCALE_DEV_HI * prior or mx < SCALE_DEV_LO * prior):
        return False
    s = prior / mx
    # 绕网格自身质心缩放 (T=identity 的世界网格: 质心缩放保持物体位置,
    # 旧的"世界原点缩放+落地"会把桌上物体砸到地面 —— 实测 wx-final)
    c = info["original_mesh"].vertices.mean(0)
    info["original_mesh"].vertices = c + s * (info["original_mesh"].vertices - c)
    report.setdefault("scale_fallback", []).append(
        {"category": category, "was_max": round(mx, 3), "prior": prior, "scale": round(s, 3)})
    if verbose_flag[0]:
        print(f"   📏 {category}: 尺度 {mx:.3f}m 偏离先验 {prior}m → 回退 (x{s:.2f}, 绕质心)", flush=True)
    return True


def _sup_capacity_fix(all_instances, refined_relations, report, verbose):
    """支撑容量检查: 被支撑物放不下时扩大支撑体足迹并网格化重排。"""
    import trimesh
    PACK = 0.55          # 桌面有效摆放系数 (圆形物体在方形面的排列效率)
    MAX_SCALE = 2.5
    # supporter name -> [被支撑实例名]
    sup_map = {}
    for name, rel in (refined_relations or {}).items():
        if rel.startswith("supported by "):
            sup = rel[len("supported by "):].strip()
            if sup and sup not in ("floor", "ground", "wall", "other objects") and "_" in sup:
                sup_map.setdefault(sup, []).append(name)

    def _get(name):
        cat, idx = name.rsplit("_", 1)
        lst = all_instances.get(cat, [])
        return (cat, int(idx), lst[int(idx)]) if int(idx) < len(lst) else None

    for sup, children in sup_map.items():
        got = _get(sup)
        if got is None:
            continue
        scat, sidx, sinfo = got
        if scat.lower() == "floor":
            continue
        sb = _wb(sinfo)
        s_area = float((sb[1][0]-sb[0][0]) * (sb[1][1]-sb[0][1]))
        need = 0.0
        kids = []
        for cname in children:
            g = _get(cname)
            if g is None:
                continue
            _, _, cinfo = g
            cb = _wb(cinfo)
            ca = float((cb[1][0]-cb[0][0]) * (cb[1][1]-cb[0][1]))
            need += ca
            kids.append((cname, cinfo, cb, ca))
        if not kids or s_area <= 1e-6:
            continue
        if need <= s_area * PACK:
            continue                                    # 放得下, 不动
        s_scale = min(float(np.sqrt(need / (s_area * PACK))), MAX_SCALE)
        if s_scale <= 1.01:
            continue
        # 扩大支撑体 x/y 足迹 (高度不变), 直接变换世界网格, T=identity
        sm = _world_mesh(sinfo)
        cx, cy = (sb[0][0]+sb[1][0])/2, (sb[0][1]+sb[1][1])/2
        sm.vertices[:, 0] = cx + s_scale * (sm.vertices[:, 0] - cx)
        sm.vertices[:, 1] = cy + s_scale * (sm.vertices[:, 1] - cy)
        sinfo["original_mesh"] = sm
        sinfo["T"] = np.eye(4)
        sb2 = _wb(sinfo)
        report.setdefault("capacity_enlarged", []).append(
            {"supporter": sup, "children": len(kids), "need_area": round(need, 3),
             "had_area": round(s_area, 3), "scale_xy": round(s_scale, 2)})
        if verbose:
            print(f"   📐 {sup}: 被支撑物需 {need:.3f}m² > 可用 {s_area*PACK:.3f}m² "
                  f"→ 足迹扩 x{s_scale:.2f}", flush=True)

        # 被支撑物网格化重排到新桌面上
        sb2 = _wb(sinfo)
        top = float(sb2[1][2])
        usable_x, usable_y = (sb2[1][0]-sb2[0][0]) - 0.12, (sb2[1][1]-sb2[0][1]) - 0.12
        cols = int(np.ceil(np.sqrt(len(kids))))
        for k, (cname, cinfo, cb, ca) in enumerate(kids):
            row, col = divmod(k, cols)
            tx = sb2[0][0] + 0.06 + usable_x * (col + 0.5) / cols
            ty = sb2[0][1] + 0.06 + usable_y * (row + 0.5) / max(1, int(np.ceil(len(kids)/cols)))
            bcx, bcy = (cb[0][0]+cb[1][0])/2, (cb[0][1]+cb[1][1])/2
            T = np.asarray(cinfo["T"], float).copy()
            T[0, 3] += tx - bcx; T[1, 3] += ty - bcy
            T[2, 3] += (top + 0.004) - float(cb[0][2])
            cinfo["T"] = T
        if verbose:
            print(f"   🔁 {len(kids)} 个被支撑物已在 {sup} 新桌面上重排", flush=True)


def _flimsy_shell_filter(all_instances, refined_relations, report, verbose):
    """薄壳碎片过滤: 同类别实体宿主附近的薄片 → 丢弃 (编号重排 + 关系同步)。

    判据: min(ext)/max(ext) < 0.08 且 max(ext) > 0.25m (大面积无厚度),
    且存在同类实体实例 (min/max > 0.2) 的 AABB 扩 0.4m 包含薄片中心。
    实测 112: 5 个 cabinet = 2 真柜体 + 3 平面薄片 (SAM3 把柜面单独成实例,
    薄片互相平行不重叠, 重叠去重天然抓不到)。"""
    infos = {}
    for cat, lst in all_instances.items():
        for i, x in enumerate(lst):
            b = _wb(x); e = b[1] - b[0]
            infos[f"{cat}_{i}"] = (cat, i, x, b, float(e.min()/max(e.max(), 1e-9)), float(e.max()))
    flimsy = {n: v for n, v in infos.items() if v[4] < 0.08 and v[5] > 0.25}
    if not flimsy:
        return
    drops = []
    for name, (cat, i, x, b, t, mx) in flimsy.items():
        c = (b[0] + b[1]) / 2
        for n2, (c2, i2, x2, b2, t2, mx2) in infos.items():
            if n2 == name or c2 != cat or t2 >= 0.2:
                continue
            if all((b2[0][k] - 0.4) <= c[k] <= (b2[1][k] + 0.4) for k in range(3)):
                drops.append((name, n2))
                break
    if not drops:
        return
    drop_names = {d[0] for d in drops}
    name_map = {}
    new_inst = {}
    for cat, lst in all_instances.items():
        kept = []
        for i, x in enumerate(lst):
            old = f"{cat}_{i}"
            if old in drop_names:
                continue
            name_map[old] = f"{cat}_{len(kept)}"
            kept.append(x)
        new_inst[cat] = kept
    all_instances.clear()
    all_instances.update(new_inst)
    for old in list(refined_relations.keys()):
        if old in drops:
            del refined_relations[old]
        elif old in name_map and name_map[old] != old:
            refined_relations[name_map[old]] = refined_relations.pop(old)
    # 关系值也要重映射: 实例改名后 "supported by 旧名" 会悬空
    # (实测 002: 删 bed_0 → bed_1 改名 bed_0, 枕头的 "bed_1" 全悬空)
    for name, rel in list(refined_relations.items()):
        if rel.startswith("supported by "):
            sup = rel[len("supported by "):].strip()
            if sup in name_map and name_map[sup] != sup:
                refined_relations[name] = f"supported by {name_map[sup]}"
    report.setdefault("flimsy_shells_dropped", []).extend(
        [{"instance": d[0], "host": d[1]} for d in drops])
    if verbose:
        print(f"   🗑️ 薄壳碎片过滤: 丢弃 {len(drops)} 个 {sorted(d[0] for d in drops)}", flush=True)


def _nested_duplicate_filter(all_instances, refined_relations, report, verbose):
    """同类别嵌套重复过滤: 用户指出视频里不可能有真实穿模 (2026-11-03)。

    判据 (从严, 防误杀真实多实例): 同类别 A/B, 小者 AABB 三轴全部被大者
    包含 (容差 5cm), 尺寸比 >1.8, 且小者顶点更少 (重复碎片通常更不完整)
    → 小者是同一物理物体被重建两次 (SAM3 过分割重复, 实测 002: 0.92m
    "小床" 100% 嵌在 2.69m 床里, 去重因尺寸差异大没抓到)。丢小留大。
    真实的并排双床不嵌套、真实嵌套碗不同类别, 都不会命中。"""
    infos = {}
    for cat, lst in all_instances.items():
        for i, x in enumerate(lst):
            b = _wb(x)
            infos[f"{cat}_{i}"] = (cat, i, b, len(x["original_mesh"].vertices),
                                   float(np.max(b[1] - b[0])))
    drops = set()
    for name, (cat, i, b, nv, mx) in infos.items():
        for name2, (cat2, i2, b2, nv2, mx2) in infos.items():
            if name2 == name or cat2 != cat or name2 in drops or name in drops:
                continue
            # 形态一: 嵌套重复 (小者被大者包含, 尺寸比悬殊)
            if mx2 > mx and mx2 / mx > 1.8 and nv < nv2:
                contained = all(b[0][k] >= b2[0][k] - 0.05 and
                                b[1][k] <= b2[1][k] + 0.05 for k in range(3))
                if contained:
                    drops.add(name)
                    report.setdefault("nested_duplicates_dropped", []).append(
                        {"instance": name, "duplicate_of": name2,
                         "size_ratio": round(mx2 / mx, 2)})
                    if verbose:
                        print(f"   🗑️ {name}: 嵌套重复 (被 {name2} 包含, "
                              f"尺寸比 {mx2/mx:.1f}x) → 丢弃", flush=True)
                    continue
            # 形态二: 近全重叠重复 (同尺寸, AABB 交集体积/小者 >70%)。
            # 一个物体被切成两个几乎重合的实例 (实测 002: 两枕头 93% 重合);
            # 真实的同类别叠放 (两枕头摞着) 是亚厘米贴合, 不会到 70%。
            ix = min(b[1][0], b2[1][0]) - max(b[0][0], b2[0][0])
            iy = min(b[1][1], b2[1][1]) - max(b[0][1], b2[0][1])
            iz = min(b[1][2], b2[1][2]) - max(b[0][2], b2[0][2])
            if ix > 0 and iy > 0 and iz > 0:
                va = float((b[1][0]-b[0][0])*(b[1][1]-b[0][1])*(b[1][2]-b[0][2]))
                vb = float((b2[1][0]-b2[0][0])*(b2[1][1]-b2[0][1])*(b2[1][2]-b2[0][2]))
                inter_ratio = ix*iy*iz / max(min(va, vb), 1e-9)
                if inter_ratio > 0.7 and max(mx, mx2)/max(min(mx, mx2), 1e-9) < 1.4:
                    drop = name if nv <= nv2 else name2
                    keep = name2 if drop == name else name
                    drops.add(drop)
                    report.setdefault("nested_duplicates_dropped", []).append(
                        {"instance": drop, "duplicate_of": keep,
                         "inter_ratio": round(inter_ratio, 2)})
                    if verbose:
                        print(f"   🗑️ {drop}: 近全重叠重复 (与 {keep} "
                              f"{inter_ratio*100:.0f}%) → 丢弃", flush=True)
                    continue
                # 形态三: AABB 部分重叠 (15-70%) 但网格级真实互穿 → 同一物体
                # 被切成多块 (实测 bpp46: 一个箱子切成 3 块, 两两 19-49%)。
                # 真实并排摆放 (L 形) 的 AABB 会相交但网格不相交 —— 用体素
                # 级互穿体积区分, 遵循"视频里没有真实穿模"原则。
                if 0.15 < inter_ratio and name not in drops and name2 not in drops:
                    x_obj = all_instances[cat][i]["original_mesh"].copy()
                    x2_obj = all_instances[cat][i2]["original_mesh"].copy()
                    x_obj.apply_transform(np.asarray(all_instances[cat][i]["T"], float))
                    x2_obj.apply_transform(np.asarray(all_instances[cat][i2]["T"], float))
                    vox = max(0.01, float(min(np.max(x_obj.extents),
                                              np.max(x2_obj.extents))) / 40)
                    v1 = x_obj.voxelized(vox)
                    v2 = x2_obj.voxelized(vox)
                    s1 = set(map(tuple, np.round(v1.points, 4).astype(float)))
                    s2 = set(map(tuple, np.round(v2.points, 4).astype(float)))
                    inter = len(s1 & s2)
                    small = min(len(s1), len(s2))
                    if small > 0 and inter / small > 0.10:
                        drop = name if nv <= nv2 else name2
                        keep = name2 if drop == name else name
                        drops.add(drop)
                        report.setdefault("nested_duplicates_dropped", []).append(
                            {"instance": drop, "duplicate_of": keep,
                             "voxel_inter": round(inter / small, 2)})
                        if verbose:
                            print(f"   🗑️ {drop}: 网格互穿重复 (与 {keep} 体素"
                                  f"互穿 {inter/small*100:.0f}%) → 丢弃", flush=True)
    if not drops:
        return
    name_map, new_inst = {}, {}
    for cat, lst in all_instances.items():
        kept = []
        for i, x in enumerate(lst):
            old = f"{cat}_{i}"
            if old in drops:
                continue
            name_map[old] = f"{cat}_{len(kept)}"
            kept.append(x)
        new_inst[cat] = kept
    all_instances.clear()
    all_instances.update(new_inst)
    for old in list(refined_relations.keys()):
        if old in drops:
            del refined_relations[old]
        elif old in name_map and name_map[old] != old:
            refined_relations[name_map[old]] = refined_relations.pop(old)
    for name, rel in list(refined_relations.items()):
        if rel.startswith("supported by "):
            sup = rel[len("supported by "):].strip()
            if sup in name_map and name_map[sup] != sup:
                refined_relations[name] = f"supported by {name_map[sup]}"


def add_ground_and_legs(all_instances, refined_relations, verbose=True):
    """Stage 5 出口调用。返回 (all_instances, report)。原地修改。"""
    report = {"legs": [], "reseated": [], "floor": None}
    verbose_flag[0] = verbose

    # 0.4) 关系消毒: 自引用 ("box_1 supported by box_1") 和指向不存在实例的
    #      关系 → 退回 floor。类别级支撑 ("supported by bed") 解析到该类别
    #      最大的实例 (床/桌这类支撑体, 重建里大的那个是主体)。
    #      不消毒的后果是真实的 (实测 box-v07: 自引用让 2.68 重贴把实例往
    #      自己顶面上贴, 抬高 0.36m; 实测 002: 类别级 "bed" 被降级成 floor,
    #      枕头留在地上被床压 100% 穿模)。
    _names_now = {f"{c}_{i}" for c, l in all_instances.items() for i in range(len(l))}
    _cat_largest = {}
    for c, l in all_instances.items():
        best, best_mx = None, -1.0
        for i, x in enumerate(l):
            b = _wb(x)
            mx = float(np.max(b[1] - b[0]))
            if mx > best_mx:
                best, best_mx = f"{c}_{i}", mx
        if best:
            _cat_largest[c] = best
    for name in list((refined_relations or {}).keys()):
        rel = refined_relations[name]
        if not rel.startswith("supported by "):
            continue
        sup = rel[len("supported by "):].strip()
        if sup == name:
            refined_relations[name] = "supported by floor"
            report.setdefault("sanitized_relations", []).append(
                {"instance": name, "was": rel})
            continue
        if sup in ("floor", "ground", "wall", "other objects", ""):
            continue
        if sup in _names_now:
            continue
        if sup in _cat_largest:               # 类别级支撑 → 该类最大实例
            refined_relations[name] = f"supported by {_cat_largest[sup]}"
            report.setdefault("sanitized_relations", []).append(
                {"instance": name, "was": rel,
                 "resolved": _cat_largest[sup]})
            continue
        refined_relations[name] = "supported by floor"
        report.setdefault("sanitized_relations", []).append(
            {"instance": name, "was": rel})

    # 0) 尺度先验回退 (在抬升/贴地之前修正尺度, 后续所有步骤用正确尺寸)
    for cat, lst in list(all_instances.items()):
        for i, info in enumerate(lst):
            _scale_prior_fallback(info, cat, report)

    # 1) 薄板桌面加腿
    raised = {}
    for cat, lst in list(all_instances.items()):
        if cat.lower() != "table":
            continue
        for i, info in enumerate(lst):
            name = f"{cat}_{i}"
            r = _synth_legs(info)
            if r is None:
                continue
            new_info, top_old, top_new = r
            lst[i] = new_info
            raised[name] = top_new - top_old
            b = _wb(new_info)
            report["legs"].append({"instance": name, "old_top": round(top_old, 3),
                                   "new_top": round(top_new, 3),
                                   "foot": [round(float(b[1][0]-b[0][0]), 2),
                                            round(float(b[1][1]-b[0][1]), 2)]})
            if verbose:
                print(f"   🦵 {name}: 薄板桌面 (高{top_old:.3f}m) 合成 4 桌腿 → 顶面 {top_new:.3f}m",
                      flush=True)

    # 2) 支撑物跟随抬升
    for name, rel in (refined_relations or {}).items():
        if not rel.startswith("supported by "):
            continue
        sup = rel[len("supported by "):].strip()
        if sup not in raised:
            continue
        dh = raised[sup]
        cat, idx = name.rsplit("_", 1)
        if cat in all_instances and int(idx) < len(all_instances[cat]):
            info = all_instances[cat][int(idx)]
            info["T"] = np.asarray(info["T"], float).copy()
            info["T"][2, 3] += dh
            report["reseated"].append({"instance": name, "raised_by": round(dh, 3)})
            if verbose:
                print(f"   ⬆️ {name}: 随 {sup} 抬升 {dh:.3f}m", flush=True)

    # 2.6) 支撑容量检查 + 扩容重排 (用户洞察: 桌面太小是拥挤问题的根因 ——
    #      被支撑物的总足迹超过支撑面时, 物体必然被挤出/悬空/沉地)。
    #      对每个有具名被支撑物的支撑体: 所需面积 > 可用面积 × 0.55 时,
    #      按 sqrt 比例扩大支撑体 x/y 足迹 (高度不变), 然后把被支撑物
    #      在新桌面上网格化重排。上限 2.5x 防荒谬。
    _sup_capacity_fix(all_instances, refined_relations, report, verbose)

    # 2.65) 薄壳碎片过滤: 无厚度的大面积实例 (min/max<0.08 且 >0.25m) 且
    #       同类别实体实例在其附近时, 是"物体表面被单独分割"的皮 (SAM3 把
    #       柜面切成独立实例, 实测 112: 2 真柜体 + 3 平面薄片) —— 丢弃。
    #       没有实体宿主的薄物体 (笔记本/盘子/砧板) 合法, 保留。
    _flimsy_shell_filter(all_instances, refined_relations, report, verbose)

    # 2.66) 同类别嵌套重复过滤 (用户: 视频里不可能有真实穿模)
    _nested_duplicate_filter(all_instances, refined_relations, report, verbose)

    # 2.68) 具名支撑重贴: 关系为 "supported by X" 且 X 在场景里, 但底面
    #       不在 X 顶面附近 (尺度回退/导入后位置漂移) → 底面贴回 X 顶面,
    #       xy 夹回 X 足迹。修尺度回退后的悬空 (实测 wx-final 耳机盒)。
    # 2.68) 具名支撑重贴: 关系为 "supported by X" 且 X 在场景里, 但底面
    #       不在 X 顶面附近 (尺度回退/导入后位置漂移) → 底面贴回 X 顶面,
    #       xy 夹回 X 足迹。修尺度回退后的悬空 (实测 wx-final 耳机盒)。
    _infos_now = {}
    for _c, _l in all_instances.items():
        for _i, _x in enumerate(_l):
            _b = _wb(_x)
            _infos_now[f"{_c}_{_i}"] = {"cat": _c, "info": _x, "bounds": _b}
    for name, rel in (refined_relations or {}).items():
        if not rel.startswith("supported by "):
            continue
        sup = rel[len("supported by "):].strip()
        if sup in ("floor", "ground", "wall", "other objects", "") or sup not in _infos_now:
            continue
        b_sup = _infos_now[sup]["bounds"]
        top = float(b_sup[1][2])
        b = _infos_now[name]["bounds"]
        if abs(float(b[0][2]) - top) <= 0.03:
            continue                        # 已贴合
        # xy 夹回支撑物足迹
        cx, cy = (b[0][0]+b[1][0])/2, (b[0][1]+b[1][1])/2
        nx = min(max(cx, b_sup[0][0]+0.03), b_sup[1][0]-0.03)
        ny = min(max(cy, b_sup[0][1]+0.03), b_sup[1][1]-0.03)
        cat, idx = name.rsplit("_", 1)
        info = all_instances[cat][int(idx)]
        T = np.asarray(info["T"], float).copy()
        T[0, 3] += nx - cx; T[1, 3] += ny - cy
        T[2, 3] += (top + 0.004) - float(b[0][2])
        info["T"] = T
        _infos_now[name]["bounds"] = _wb(info)
        report.setdefault("reseated_on_supporter", []).append(
            {"instance": name, "supporter": sup, "top": round(top, 3)})
        if verbose:
            print(f"   🔁 {name}: 重贴到 {sup} 顶面 (z={top+0.004:.3f})", flush=True)

    # 2.7) 沉地兜底: 底面 < -3cm 的实例无论什么关系都抬回地面 ——
    #      场景里不存在"地下"这种合法状态 (实测 151: 11 个碗沉地 0.04~0.64m,
    #      关系是 other objects, 落地补正只认 floor 关系所以没人管)。
    #      被支撑物跟随: 支撑体抬回时, "supported by 它" 的实例不同步抬会
    #      悬空/陷入 (实测 wx-v06: 桌子被抢救 +0.72m, 桌上的耳机盒留在原地
    #      陷入 -0.71m)。
    _lifted = {}
    for cat, lst in all_instances.items():
        if cat.lower() == "floor":
            continue
        for i, info in enumerate(lst):
            b = _wb(info)
            if float(b[0][2]) < -0.03:
                _lift = -float(b[0][2]) + 0.002
                info["T"] = np.asarray(info["T"], float).copy()
                info["T"][2, 3] += _lift
                _lifted[f"{cat}_{i}"] = _lift
                report.setdefault("rescued_below_floor", []).append(
                    {"instance": f"{cat}_{i}", "was": round(float(b[0][2]), 3)})
                if verbose:
                    print(f"   ⛑️ {cat}_{i}: 沉地 {b[0][2]:.3f}m → 抬回地面", flush=True)
    if _lifted:
        for name, rel in (refined_relations or {}).items():
            if not rel.startswith("supported by "):
                continue
            sup = rel[len("supported by "):].strip()
            if sup not in _lifted:
                continue
            c2, i2 = name.rsplit("_", 1)
            if c2 in all_instances and int(i2) < len(all_instances[c2]):
                info2 = all_instances[c2][int(i2)]
                b2 = _wb(info2)
                if float(b2[0][2]) < -0.03:   # 自己没沉才跟随
                    info2["T"] = np.asarray(info2["T"], float).copy()
                    info2["T"][2, 3] += _lifted[sup]
                    report.setdefault("rescued_below_floor", []).append(
                        {"instance": name, "followed": sup,
                         "lift": round(_lifted[sup], 3)})
                    if verbose:
                        print(f"   ⬆️ {name}: 随 {sup} 抬回 {_lifted[sup]:.2f}m",
                              flush=True)

    # 2.75) 悬空抢救: floor 关系但底面悬高 >0.25m 且下方无承接面 (没有任何
    #       实例的顶面在底面 3cm 内且 xy 相交) → 落回地面; 其被支撑物跟随。
    #       典型成因: 半截重建 (实测 box-v07 泡沫垫堆只建出上半截, 垫子悬在
    #       1.54m) —— 场景里不存在"凭空悬空"的合法状态。
    def _has_support_beneath(b):
        for c2, l2 in all_instances.items():
            if c2.lower() == "floor":
                continue
            for x2 in l2:
                b2 = _wb(x2)
                if abs(float(b2[1][2]) - float(b[0][2])) > 0.03:
                    continue
                ox = min(b[1][0], b2[1][0]) - max(b[0][0], b2[0][0])
                oy = min(b[1][1], b2[1][1]) - max(b[0][1], b2[0][1])
                if ox > 0.05 and oy > 0.05:
                    return True
        return False

    dropped = {}
    for cat, lst in all_instances.items():
        if cat.lower() == "floor":
            continue
        for i, info in enumerate(lst):
            name = f"{cat}_{i}"
            rel = (refined_relations or {}).get(name, "supported by floor")
            sup = rel[len("supported by "):].strip() if rel.startswith("supported by ") else ""
            if sup not in ("floor", "ground", ""):
                continue                    # 具名支撑交给 2.68 重贴处理
            b = _wb(info)
            # 阈值对齐体检悬空容差 (GAP_TOL 0.03 + 余量): floor 关系悬空
            # 7cm 也是悬空 (实测 2chair-v06 瓶子, 旧阈值 0.25m 漏掉)
            if float(b[0][2]) <= 0.04:
                continue
            if _has_support_beneath(b):
                continue
            drop = float(b[0][2])
            info["T"] = np.asarray(info["T"], float).copy()
            info["T"][2, 3] -= drop
            dropped[name] = drop
            report.setdefault("rescued_floating", []).append(
                {"instance": name, "was_bottom": round(drop, 3)})
            if verbose:
                print(f"   ⛑️ {name}: 悬空 {drop:.2f}m 无承接 → 落回地面", flush=True)
    if dropped:
        # 被支撑物跟随落下的实例
        for name, rel in (refined_relations or {}).items():
            if not rel.startswith("supported by "):
                continue
            sup = rel[len("supported by "):].strip()
            if sup not in dropped:
                continue
            c2, i2 = name.rsplit("_", 1)
            if c2 in all_instances and int(i2) < len(all_instances[c2]):
                info2 = all_instances[c2][int(i2)]
                info2["T"] = np.asarray(info2["T"], float).copy()
                info2["T"][2, 3] -= dropped[sup]
                report.setdefault("rescued_floating", []).append(
                    {"instance": name, "followed": sup, "drop": round(dropped[sup], 3)})
                if verbose:
                    print(f"   ⬇️ {name}: 随 {sup} 落地 {dropped[sup]:.2f}m", flush=True)

    # 2.8) 小物体支撑吸附重排: 关系无关 —— 悬空 >5cm 或与它物穿模的小
    #      物体 (max_ext <= 0.5m) → 吸附到合适支撑面 (顶面高度 0.2-1.6m,
    #      足迹放得下, 落点零重叠), 关系更新为该支撑体。
    #      资产复用的吸附逻辑搬给存量实例 —— 此前 "other objects"/floor
    #      关系谁都不管 (实测 2chair-v06: 瓶子 floor 关系悬空 7cm 且 100%
    #      陷在椅子里, Stage5 分离未收敛, 出口自检只报不修)。
    try:
        from tools.silhouette_align import _overlap_pairs as _overlap_pairs_local
    except Exception:
        _overlap_pairs_local = None
    _infos_28 = {}
    for c, l in all_instances.items():
        for i, x in enumerate(l):
            _infos_28[f"{c}_{i}"] = (c, i, x, _wb(x))
    _overlap_now = _overlap_pairs_local(all_instances) if _overlap_pairs_local else set()
    for name, (cat, i, info, b) in list(_infos_28.items()):
        if cat.lower() in ("floor",) or float(np.max(b[1] - b[0])) > 0.5:
            continue
        float_bad = float(b[0][2]) > 0.05 and not _has_support_beneath(b)
        pen_bad = any(name in p for p in _overlap_now)
        if not (float_bad or pen_bad):
            continue
        # 候选支撑: 高度合理、足迹放得下, 按面积降序; 落点零重叠才收
        best = None
        mx_e = float(np.max(b[1] - b[0]))
        for n2, (c2, i2, x2, b2) in _infos_28.items():
            if n2 == name or c2 == "floor":
                continue
            top = float(b2[1][2])
            if top < 0.2 or top > 1.6:
                continue
            if (b2[1][0]-b2[0][0]) < (b[1][0]-b[0][0]) + 0.02 or \
               (b2[1][1]-b2[0][1]) < (b[1][1]-b[0][1]) + 0.02:
                continue
            area2 = (b2[1][0]-b2[0][0]) * (b2[1][1]-b2[0][1])
            if best is None or area2 > best[0]:
                best = (area2, n2, b2, top)
        if best is None:
            continue
        _, n_sup, b_sup, top = best
        cx, cy = (b[0][0]+b[1][0])/2, (b[0][1]+b[1][1])/2
        scx, scy = (b_sup[0][0]+b_sup[1][0])/2, (b_sup[0][1]+b_sup[1][1])/2
        # 落点偏移搜索: 支撑面中心可能已被占 (实测 002: 枕头+帽子同吸床心
        # → 100% 互穿), 绕中心网格找第一个零重叠落点
        hwx = (b[1][0]-b[0][0])/2
        hdy = (b[1][1]-b[0][1])/2
        placed = False
        for dx, dy in [(0, 0), (0.12, 0), (-0.12, 0), (0, 0.12), (0, -0.12),
                       (0.24, 0), (-0.24, 0), (0, 0.24), (0, -0.24),
                       (0.12, 0.12), (-0.12, 0.12), (0.12, -0.12), (-0.12, -0.12),
                       (0.36, 0), (-0.36, 0), (0, 0.36), (0, -0.36)]:
            px, py = scx + dx, scy + dy
            margin = 0.02
            if not (b_sup[0][0] + hwx + margin <= px <= b_sup[1][0] - hwx - margin
                    and b_sup[0][1] + hdy + margin <= py <= b_sup[1][1] - hdy - margin):
                continue                    # 落点超出支撑足迹
            info["T"] = np.asarray(info["T"], float).copy()
            info["T"][0, 3] += px - cx
            info["T"][1, 3] += py - cy
            info["T"][2, 3] += (top + 0.004) - float(b[0][2])
            pairs = _overlap_pairs_local(all_instances) if _overlap_pairs_local else set()
            if not any(name in p for p in pairs):
                placed = True
                break
            info["T"] = np.asarray(info["T"], float).copy()   # 回滚试下一个落点
            info["T"][0, 3] -= px - cx
            info["T"][1, 3] -= py - cy
            info["T"][2, 3] -= (top + 0.004) - float(b[0][2])
        if not placed:
            continue
        refined_relations[name] = f"supported by {n_sup}"
        _overlap_now = _overlap_pairs_local(all_instances)
        report.setdefault("small_object_resnapped", []).append(
            {"instance": name, "supporter": n_sup,
             "was": {"float": float_bad, "penetrate": pen_bad}})
        if verbose:
            print(f"   🧲 {name}: 吸附到 {n_sup} 顶面 (z={top+0.004:.3f})",
                  flush=True)

    # 3) 地板基准面
    bs = [_wb(x) for v in all_instances.values() for x in v]
    if bs:
        ux0 = min(b[0][0] for b in bs); ux1 = max(b[1][0] for b in bs)
        uy0 = min(b[0][1] for b in bs); uy1 = max(b[1][1] for b in bs)
        cx, cy = (ux0 + ux1) / 2, (uy0 + uy1) / 2
        sx = max(ux1 - ux0 + FLOOR_MARGIN, 3.0)
        sy = max(uy1 - uy0 + FLOOR_MARGIN, 3.0)
        import trimesh
        # ── 避免双地板 ──
        # 地板有两个来源: (a) Stage2.5 的 floor 分割实例, (b) 这里生成的基准面。
        # 两者都 append 到 all_instances["floor"] → 场景里出现 floor_0 + floor_1,
        # 完全重叠 100%。实测 121/151/002 三个场景都有这个问题, 并且会让
        # placement_audit 把它们算成穿模对。
        # 处理: 已有分割地板时, 只把它压到 z=0 作为基准(保留真实几何),
        # 不再追加合成平面; 没有地板时才生成。
        _existing = all_instances.get("floor") or []
        if _existing:
            for _fi in _existing:
                _b = _wb(_fi)
                if abs(float(_b[0][2])) > 1e-3:
                    _fi["T"] = np.asarray(_fi["T"], float).copy()
                    _fi["T"][2, 3] -= float(_b[0][2])
            report["floor"] = {"source": "segmented",
                               "n": len(_existing),
                               "note": "已有分割地板, 跳过生成合成基准面"}
            if verbose:
                print(f"   ⬜ 地板: 复用已有分割地板 {len(_existing)} 个"
                      f" (已对齐 z=0), 不再追加合成面", flush=True)
        else:
            floor = trimesh.creation.box(extents=[sx, sy, 0.02])
            floor.apply_translation([cx, cy, -0.009])
            all_instances.setdefault("floor", []).append(
                {"original_mesh": floor, "T": np.eye(4)})
            report["floor"] = {"source": "synthetic",
                               "size": [round(sx, 1), round(sy, 1)],
                               "center": [round(float(cx), 2), round(float(cy), 2)]}
            if verbose:
                print(f"   ⬜ 地板基准面(合成): {sx:.1f}x{sy:.1f}m "
                      f"@ ({cx:.2f},{cy:.2f})", flush=True)
    return all_instances, report


def verify_scene_ground(all_instances, refined_relations, output_path):
    """出口自检: 沉地/悬空/倒置 计数, 落盘 ground_report.json。"""
    report = {"n_below_floor": 0, "n_floating": 0, "n_inverted": 0}
    for cat, lst in all_instances.items():
        for i, info in enumerate(lst):
            m = _world_mesh(info)
            b = m.bounds
            if float(b[0][2]) < -0.03:
                report["n_below_floor"] += 1
            rel = (refined_relations or {}).get(f"{cat}_{i}", "")
            if rel == "supported by floor" and float(b[0][2]) > 0.05:
                report["n_floating"] += 1
            up = float((np.asarray(info["T"])[:3, :3] @ np.array([0, 1, 0.]))[2])
            if up < -0.3:
                report["n_inverted"] += 1
    import json, os
    if output_path:
        with open(os.path.join(output_path, "ground_report.json"), "w") as f:
            json.dump(report, f, indent=1)
    return report

def _horizontal_furniture_top(xyz, faces):
    """Area-weighted upper planar patch in Z-up space, independent of category labels."""
    tri = xyz[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = .5 * np.linalg.norm(cross, axis=1)
    centers = tri.mean(axis=1)
    height = np.ptp(xyz[:, 2])
    keep = ((centers[:, 2] > xyz[:, 2].max() - .28 * height)
            & (np.abs(cross[:, 2]) > 1.6 * area) & (area > 0))
    f, weights = centers[keep], area[keep]
    for _ in range(4):
        if len(f) < 3 or weights.sum() <= 0:
            return None
        mid = np.average(f, axis=0, weights=weights)
        d = f - mid
        vals, axes = np.linalg.eigh((d * weights[:, None]).T @ d)
        normal = axes[:, 0]
        if normal[2] < 0:
            normal = -normal
        dist = np.abs(d @ normal)
        mask = dist <= max(.005 * height, np.percentile(dist, 78))
        f, weights = f[mask], weights[mask]
    if (normal[2] < .8 or len(f) < 3 or vals[1] <= 0 or vals[0] > .012 * vals[1]
            or weights.sum() < .12 * np.prod(np.ptp(xyz[:, :2], axis=0))):
        return None
    return normal


def expects_flat_top(uid):
    return uid.rsplit("_", 1)[0].lower() in {
        "table", "cabinet", "desk", "nightstand", "dresser", "sideboard"}


def floor_fit_candidates(glb, mapping, masks, points, confidence):
    """Check floor contact polygons against same-instance Z-up observations."""
    from scipy.spatial import ConvexHull, QhullError, cKDTree
    from scipy.spatial.transform import Rotation
    import trimesh
    scene = trimesh.load(glb, force="scene", process=False)
    result = {}
    for uid, parent in mapping.items():
        if parent != "floor":
            continue
        cat, idx = uid.rsplit("_", 1)
        flat_top = expects_flat_top(uid)
        if not flat_top and uid not in mapping.values():
            continue
        row = result[uid] = {"status": "insufficient_evidence", "flat_top_expected": flat_top}
        if uid not in scene.graph.nodes_geometry:
            row["reason"] = "missing_glb_node"
            continue
        matrix, geom = scene.graph.get(uid)
        xyz = trimesh.transform_points(scene.geometry[geom].vertices, matrix)[:, [0, 2, 1]]
        xyz[:, 1] *= -1
        if len(xyz) < 4 or not np.isfinite(xyz).all():
            continue
        center = (xyz.min(0) + xyz.max(0)) / 2
        span = np.ptp(xyz, axis=0)
        unit = min(span[:2])
        if unit < 1e-6:
            continue
        # A geometric stability screen, not a mass/inertia estimate.
        def margin(vertices, band=.003):
            low = vertices[vertices[:, 2] <= vertices[:, 2].min() + band * unit, :2]
            if len(low) < 3:
                return -1.
            try:
                eq = ConvexHull(low).equations
            except QhullError:
                return -1.
            return float(-np.max(eq[:, :2] @ center[:2] + eq[:, 2]) / unit)
        before = margin(xyz)
        row.update(base_margin=before, minimum_z=float(xyz[:, 2].min()))
        if points is None or confidence is None:
            continue
        samples = {}
        groups = (masks or {}).get(cat, [])
        if not idx.isdigit() or int(idx) >= len(groups):
            row["reason"] = "missing_instance_mask"
            continue
        for entry in groups[int(idx)]:
            i = int(entry["frame_id"])
            mask = np.asarray(entry.get("mask")).squeeze()
            if not 0 <= i < len(points) or mask.shape != points[i].shape[:2]:
                continue
            conf = np.asarray(confidence[i]).squeeze()
            if conf.shape != mask.shape:
                continue
            valid = (mask > 0) & np.isfinite(conf) & np.isfinite(points[i]).all(-1)
            if valid.sum() < 80:
                continue
            sample = np.asarray(points[i])[valid & (conf >= np.median(conf[valid]))]
            samples[i] = sample[::max(1, len(sample)//800)]
        if len(samples) < 2:
            continue
        try:
            hull = ConvexHull(xyz)
        except QhullError:
            continue
        tree = cKDTree(xyz)
        # Score the pose MobRT will actually use, including the final Z snap.
        # Use alternating views for XY fitting and acceptance respectively.
        ordered = sorted(samples)
        train = [samples[i] for i in ordered[::2]]
        held = [samples[i] for i in ordered[1::2]]
        def errors(rotation, shift, views):
            return np.asarray([np.median(tree.query(
                (obs - center - shift) @ rotation + center)[0]) / unit for obs in views])
        identity = np.eye(3)
        zero = np.zeros(3)
        snap = np.array([0., 0., -xyz[:, 2].min()])
        before_errors = errors(identity, zero, held)
        baseline = errors(identity, snap, held)
        row.update(views=len(samples), fit_frames=ordered[::2], validation_frames=ordered[1::2],
                   residual_before=float(np.median(before_errors)),
                   residual_native_snap=float(np.median(baseline)),
                   native_snap_z=float(snap[2]), status="needs_geometry_review")
        # Native floor seating can remove a vertical offset without deforming the mesh.
        # Screen both poses before rejecting the support; the final error bound remains.
        if min(row["residual_before"], row["residual_native_snap"]) > .10:
            row.update(reason="point_mesh_residual_before_rotation", candidates_checked=0)
            continue
        down = np.array([0., 0., -1.])
        normals = hull.equations[:, :3]
        normals = normals[normals[:, 2] <= -np.cos(np.deg2rad(12))]
        normals = normals[np.argsort(normals[:, 2], kind="stable")]
        row.update(reason="no_near_vertical_bottom_normal", candidates_checked=0,
                   stable_candidates=0, accepted_candidates=0)
        _, indices = np.unique(np.round(normals, 3), axis=0, return_index=True)
        indices = np.sort(indices)
        if len(indices) > 64:
            indices = indices[np.linspace(0, len(indices)-1, 64, dtype=int)]
        best = None
        top = None
        if flat_top:
            top = _horizontal_furniture_top(xyz, scene.geometry[geom].faces)
            if top is None:
                row.update(reason="no_reliable_top_plane")
                continue
            row["initial_top_deg"] = float(np.degrees(np.arccos(np.clip(top[2], -1., 1.))))
        direct = top is not None and top[2] < np.cos(np.deg2rad(1.))
        for normal in ([-top] if direct else [down] if flat_top else np.vstack((down, normals[indices]))):
            row["candidates_checked"] += 1
            rotation = Rotation.align_vectors([down], [normal])[0].as_matrix()
            rotated = (xyz - center) @ rotation.T + center
            after = margin(rotated)
            if direct:
                # Near-base coverage only screens the orientation. Exact contact
                # still requires SAPIEN, even with a broad near-base footprint.
                broad = margin(rotated, .035)
                row.update(method="level_top", top_normal=top.tolist(), near_base_margin=broad,
                           top_error_deg=float(np.degrees(np.arccos(np.clip((rotation @ top)[2], -1, 1)))))
                if broad < .025:
                    continue
            elif after < .025:
                continue
            row["stable_candidates"] += 1
            shift = np.array([0., 0., -rotated[:, 2].min()])
            # Robust point-to-mesh-vertex correspondence. Equal weight per view;
            # Z is already constrained, so do not let ICP lift the support.
            proposals = [shift.copy()]
            for _ in range(6):
                updates = []
                for obs in train:
                    local = (obs - center - shift) @ rotation + center
                    dist, match = tree.query(local)
                    good = dist <= min(.12 * unit, np.quantile(dist, .75))
                    if good.sum() >= 32:
                        delta = (local[good] - xyz[match[good]]) @ rotation.T
                        updates.append(np.median(delta[:, :2], axis=0))
                if not updates:
                    break
                step = np.median(updates, axis=0)
                if np.linalg.norm(step) < .0005 * unit:
                    break
                shift[:2] += step
                if np.linalg.norm(shift[:2]) > .05 * unit:
                    break
                proposals.append(shift.copy())
            move = min(proposals, key=lambda v: np.median(errors(rotation, v, train)))
            error = errors(rotation, move, held)
            score = float(np.median(error))
            if not np.isfinite(error).all():
                continue
            mismatch = (score > .10
                    or score > row["residual_before"] + .005
                    or np.any(error > baseline + .005))
            if mismatch:
                continue
            if not direct and before >= .025 and score >= row["residual_native_snap"] - .001:
                continue
            row["accepted_candidates"] += 1
            degrees = float(np.degrees(np.arccos(np.clip(-normal[2], -1., 1.))))
            rank = (score, -after, degrees)
            if best is None or rank < best:
                best = rank
                row.update(status="candidate", reason="stable_and_consistent",
                           rotation=rotation.tolist(), base_margin_after=after,
                           offset_xy=move[:2].tolist(), predicted_snap_z=float(move[2]),
                           degrees=degrees, residual_after=score)
                if direct and after < .025:
                    row.update(status="level_review", reason="verify_bottom_contact")
        if best is None:
            if (before >= .025 and row["residual_native_snap"] <= .10
                    and row["residual_native_snap"] <= row["residual_before"] + .005):
                row.update(status="keep_supported", reason="native_pose_preferred")
            else:
                row["reason"] = ("point_mesh_residual_after_snap" if row["stable_candidates"]
                                 else "insufficient_bottom_contact_polygon")
    return result

def seat_floor_leaves(meshes, mapping, max_angle=32.):
    """Rigidly seat unladen floor objects on a nearby stable convex-hull facet."""
    from scipy.spatial.transform import Rotation
    from scipy.spatial import ConvexHull, QhullError
    updates, audit = {}, {}
    for name, mesh in meshes.items():
        if mapping.get(name) != "floor" or name in mapping.values():
            continue
        row = audit[name] = {"status": "review"}
        try:
            hull = mesh.convex_hull
        except (ValueError, QhullError):
            continue
        xyz = np.asarray(hull.vertices)
        center = hull.center_mass
        if not np.isfinite(center).all() or hull.volume <= 0:
            continue
        down = np.array([0., 0., -1.])
        normals = hull.face_normals
        ids = np.flatnonzero(normals @ down >= np.cos(np.deg2rad(max_angle)))
        candidates = []
        # A stable face contains the projection of the convex body's centroid.
        for i in ids:
            normal = normals[i]
            tri = hull.triangles[i]
            edges = np.roll(tri, -1, axis=0) - tri
            if np.min(np.cross(edges, center - tri) @ normal) < -1e-10:
                continue
            rot = Rotation.align_vectors([down], [normal])[0].as_matrix()
            pts = (xyz - center) @ rot.T
            low = pts[:, 2].min()
            band = min(np.ptp(pts[:, :2], axis=0))
            if band <= 1e-6:
                continue
            try:
                face = ConvexHull(pts[pts[:, 2] <= low + .005 * band, :2])
            except QhullError:
                continue
            margin = -face.equations[:, 2].max() / band
            if margin < .025:
                continue
            angle = float(np.degrees(np.arccos(np.clip(-normal[2], -1, 1))))
            candidates.append((angle, float(margin), rot, low))
        if not candidates:
            row["reason"] = "no_nearby_stable_face"
            continue
        angle, margin, rot, low = min(candidates, key=lambda x: x[0])
        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = center - rot @ center
        T[2, 3] -= center[2] + low
        row.update(rotation_deg=angle, margin=margin, transform=T.tolist())
        if angle < .25:
            row.update(status="already_seated")
            continue
        meshes[name] = mesh.copy().apply_transform(T)
        updates[name] = T
        row.update(status="candidate")
    return updates, audit


def restore_static_surface(item, entries, points, confidence):
    # Opt-in stationary furniture only. Never use later observations for movable props.
    from scipy.spatial import cKDTree
    mesh = _world_mesh(item)
    span = float(min(mesh.extents[:2]))
    if span <= 0 or mesh.extents[2] > .22*span or mesh.visual.kind != "vertex":
        raise ValueError("Expected a thin static vertex-colored support")
    anchor = item.get("first_observation_anchor") or {}
    first, source = int(anchor["frame_id"]), int(anchor["mesh_frame_id"])
    views = {}
    sizes = {}
    for e in entries:
        fid = int(e["frame_id"])
        mask = np.asarray(e["mask"]).squeeze() > 0
        valid = mask & np.isfinite(points[fid]).all(-1)
        if confidence is not None:
            cf = np.asarray(confidence[fid]).squeeze()
            valid &= np.isfinite(cf) & (cf>0)
            if valid.any():
                valid &= cf >= np.percentile(cf[valid], 20)
        obs = points[fid][valid]
        if len(obs) >= 96:
            sizes[fid] = len(obs)
            views[fid] = obs[::max(1,len(obs)//3000)]
    if source not in views or first not in views or first == source:
        raise ValueError("No separate mesh and initial observations")
    def center_z(v):
        return float(np.median(v[:,2]))
    good = [i for i in sorted(views) if sizes[i] >= .45*max(sizes.values())
            and np.ptp(np.percentile(views[i][:,2],[10,90])) < .06*span]
    if len(good)<4 or source not in good:
        raise ValueError("Insufficient planar support observations")
    ref = views[source]
    top = center_z(ref)
    if (abs(center_z(views[first])-top)<.2*span or sizes[first]>.25*sizes[source]
            or top<=mesh.extents[2] or abs(top-mesh.bounds[1,2])<.2*span):
        raise ValueError("No clear initial support mask conflict")
    lo, hi = np.percentile(ref[:,:2],[1,99],axis=0)
    if np.any((hi-lo)<.62*mesh.extents[:2]) or np.any((hi-lo)>1.25*mesh.extents[:2]):
        raise ValueError("Support footprint incompatible with original asset")
    shift = np.r_[(lo+hi)/2-mesh.bounds.mean(axis=0)[:2], top-mesh.bounds[1,2]]
    tree = cKDTree(mesh.vertices)
    checks = {}
    for i in good:
        if i==source:continue
        obs=views[i]
        before=float(np.median(tree.query(obs)[0]))
        after=float(np.median(tree.query(obs-shift)[0]))
        checks[i]=dict(before=before,after=after,z=center_z(obs),
                       passed=bool(after<.06*span and after<before*.5 and abs(center_z(obs)-top)<.04*span))
    if sum(v["passed"] for v in checks.values()) < max(3,.75*len(checks)):
        raise ValueError("Held-out support observations inconsistent")
    mesh.apply_translation(shift)
    fitted = _synth_legs(dict(original_mesh=mesh,T=np.eye(4)),observed_top=top)
    if fitted is None:
        raise ValueError("No positive clearance to floor")
    item.update(fitted[0])
    item["first_observation_anchor"] = dict(anchor,frame_id=source,previous_frame_id=first,
        static_surface_repair=True,previous_offset=anchor.get("offset"),offset=None,translation_applied=False)
    return dict(status="applied",method="static_surface_multiview",inferred_support_legs=4,
                source_frame=source, rejected_frame=first, rejected_z=center_z(views[first]),
                top=top, shift=shift.tolist(), validation=checks)
