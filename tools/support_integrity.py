"""Support-chain integrity and cross-stage instance reconciliation for Stage 5.

Diagnostics only: nothing here mutates poses, meshes or the relation mapping.
Stage 5 asks the VLM for direct supports, MobRT A03 still resolves geometry;
these helpers record what the relation graph actually proves, which support
link is broken and which downstream objects depend on it, and whether every
stage kept the same instances.
"""
from __future__ import annotations

import json
from pathlib import Path

GRID_NODE = "grid_z0"
TERMINAL = ("floor", "unknown")


def _overlap(lo_a, hi_a, lo_b, hi_b, tol):
    """True when two XZ footprints overlap within `tol` on every horizontal axis."""
    return not any(max(float(a), float(c)) > min(float(b), float(d)) + tol
                   for a, b, c, d in zip(lo_a, hi_a, lo_b, hi_b))


def analyze_support_map(mapping, node_ids=None, footprints=None, tol=0.01):
    """Walk every support chain to floor; report direct breaks and victims.

    `mapping`: {instance_id: parent_id | "floor" | "unknown"}.
    `node_ids`: optional expected instance universe.  A parent that is not in
    `mapping` means the referenced supporting instance has no asset/instance
    (never a valid support edge).
    `footprints`: optional {instance_id: (xz_min, xz_max)} for horizontal
    conflict checks, matching the historical Stage 5 check.
    """
    if not isinstance(mapping, dict):
        raise TypeError("support mapping must be a dict")
    nodes = set(mapping)
    if node_ids:
        nodes |= set(node_ids)
    per = {}
    for uid in sorted(nodes):
        chain = []
        cur = uid
        reaches_floor = False
        kind = None
        break_instance = None
        missing_ref = None
        cycle_nodes = None
        while True:
            chain.append(cur)
            parent = mapping.get(cur, "unknown")
            if parent == "floor":
                reaches_floor = True
                break
            if parent == "unknown":
                kind, break_instance = "unknown", cur
                break
            if not isinstance(parent, str):
                kind, break_instance = "invalid_parent", cur
                break
            if parent == cur:
                kind, break_instance = "self_loop", cur
                cycle_nodes = [cur]
                break
            if parent not in nodes:
                kind, break_instance = "missing_asset", cur
                missing_ref = parent
                break
            if parent in chain:
                cycle_nodes = chain[chain.index(parent):]
                kind, break_instance = "cycle", min(cycle_nodes)
                break
            cur = parent
        conflict = False
        conflict_parent = None
        if footprints is not None:
            direct_parent = mapping.get(uid)
            if (isinstance(direct_parent, str) and direct_parent not in TERMINAL
                    and uid in footprints and direct_parent in footprints):
                lo, hi = footprints[uid]
                plo, phi = footprints[direct_parent]
                if not _overlap(lo, hi, plo, phi, tol):
                    conflict = True
                    conflict_parent = direct_parent
        if kind == "cycle" and break_instance is not None:
            # Normalise every member / descendant of the same cycle to one break node.
            break_instance = min(cycle_nodes) if cycle_nodes else min([uid])
        per[uid] = {
            "parent": mapping.get(uid, "unknown"),
            "chain": chain,
            "reaches_floor": reaches_floor,
            "break_kind": kind,
            "break_instance": break_instance,
            "missing_reference": missing_ref,
            "cycle": cycle_nodes,
            "geometric_conflict": conflict,
            "conflict_parent": conflict_parent,
        }

    breaks = {}
    for uid, info in per.items():
        if info["reaches_floor"]:
            continue
        key = info["break_instance"]
        entry = breaks.setdefault(key, {
            "instance": key,
            "kind": info["break_kind"],
            "parent": info["missing_reference"] or per.get(key, {}).get("parent", "unknown"),
            "cycle": info["cycle"],
            "affected": [],
        })
        if uid != key:
            entry["affected"].append(uid)
    direct_breaks = []
    for key in sorted(breaks):
        entry = breaks[key]
        entry["affected"] = sorted(set(entry["affected"]))
        direct_breaks.append(entry)

    cycle_groups = sorted({tuple(sorted(set(info["cycle"]))) for info in per.values()
                           if info["break_kind"] == "cycle" and info["cycle"]})
    conflicts = [{"instance": uid, "parent": info["conflict_parent"]}
                 for uid, info in sorted(per.items()) if info["geometric_conflict"]]
    return {
        "node_count": len(nodes),
        "universe": sorted(nodes),
        "ok": sorted(uid for uid, info in per.items() if info["reaches_floor"]),
        "unresolved": sorted(uid for uid, info in per.items() if not info["reaches_floor"]),
        "direct_breaks": direct_breaks,
        "cycles": [list(group) for group in cycle_groups],
        "geometric_conflicts": conflicts,
        "missing_references": sorted({info["missing_reference"] for info in per.values()
                                      if info["missing_reference"]}),
        "floor_only": bool(mapping) and all(parent == "floor" for parent in mapping.values()),
        "chains": {uid: info["chain"] for uid, info in sorted(per.items())},
    }


def recheck_missing_assets(support_map, stage1_categories=None, masks=None,
                           all_instances=None, node_ids=None):
    """Trace parents named in the support graph but absent from instance assets.

    Backtracks Stage 1 categories and SAM3 mask counts to tell whether the
    supporting object was never recognised, lost at segmentation, or lost
    during Stage 3 asset generation.  Never invents a parent.
    """
    nodes = set(support_map) | set(node_ids or [])
    refs = {}
    for uid, parent in support_map.items():
        if (isinstance(parent, str) and parent not in nodes
                and parent not in TERMINAL):
            refs.setdefault(parent, []).append(uid)
    out = []
    for ref in sorted(refs):
        hint = ref.startswith("missing:")
        category = ref[8:].strip().lower() if hint else ref
        if not hint and category.rpartition("_")[2].isdigit() and "_" in category:
            category = category.rsplit("_", 1)[0]
        in_stage1 = (category in set(stage1_categories)) if stage1_categories is not None else None
        mask_count = (len(masks.get(category, [])) if category in masks else 0) if masks is not None else None
        asset_count = (len(all_instances.get(category, [])) if category in all_instances else 0) if all_instances is not None else None
        if in_stage1 is False:
            finding = "stage1_category_absent"
        elif in_stage1 and mask_count == 0:
            finding = "stage1_category_without_sam3_mask"
        elif in_stage1 and asset_count == 0:
            finding = "sam3_mask_exists_but_asset_missing"
        else:
            finding = "reference_not_in_allowed_instances"
        out.append({
            "reference": ref,
            "source": "visual_hint_unverified" if hint else "invalid_reference",
            "category": category,
            "referenced_by": sorted(set(refs[ref])),
            "in_stage1": in_stage1,
            "mask_instances": mask_count,
            "asset_instances": asset_count,
            "finding": finding,
        })
    return out


def reconcile_instances(stage1_categories=None, masks=None, all_instances=None,
                        basic_glb_nodes=None, graph_nodes=None, final_glb_nodes=None):
    """Compare instance IDs/counts across Stage 1, 2, 3 and 5 artifacts."""
    def _mask_ids(masks):
        return sorted(f"{cat}_{i}" for cat, group in masks.items() for i in range(len(group)))

    def _asset_ids(instances):
        return sorted(f"{cat}_{i}" for cat, group in instances.items() for i in range(len(group)))

    stage_lists = {}
    if stage1_categories is not None:
        stage_lists["stage1_categories"] = sorted(stage1_categories)
    if masks is not None:
        stage_lists["stage2_sam3_instances"] = _mask_ids(masks)
    if all_instances is not None:
        stage_lists["stage3_assets"] = _asset_ids(all_instances)
    if basic_glb_nodes is not None:
        stage_lists["stage3_basic_glb"] = sorted(basic_glb_nodes)
    if graph_nodes is not None:
        stage_lists["stage5_support_graph"] = sorted(graph_nodes)
    if final_glb_nodes is not None:
        stage_lists["stage5_final_glb"] = sorted(final_glb_nodes)

    order = [name for name in ("stage1_categories", "stage2_sam3_instances",
                               "stage3_assets", "stage3_basic_glb",
                               "stage5_support_graph", "stage5_final_glb")
             if name in stage_lists]
    stages = {name: {"count": len(stage_lists[name]), "ids": stage_lists[name]}
              for name in order}
    transitions = {}
    for prev_name, next_name in zip(order, order[1:]):
        if prev_name == "stage1_categories" or next_name == "stage1_categories":
            continue
        prev, nxt = set(stage_lists[prev_name]), set(stage_lists[next_name])
        transitions[f"{prev_name} -> {next_name}"] = {
            "only_previous": sorted(prev - nxt),
            "only_next": sorted(nxt - prev),
            "consistent": prev == nxt,
        }

    missing_assets, extra_categories = [], []
    if stage1_categories is not None:
        ref_key = ("stage2_sam3_instances" if "stage2_sam3_instances" in stage_lists
                   else "stage3_assets" if "stage3_assets" in stage_lists else None)
        ref_cats = ({uid.rsplit("_", 1)[0] for uid in stage_lists[ref_key]}
                    if ref_key else set())
        stage1_set = set(stage_lists["stage1_categories"])
        for category in sorted(stage1_set - ref_cats):
            mask_count = (len(masks.get(category, [])) if category in masks else 0) if masks is not None else None
            asset_count = (len(all_instances.get(category, [])) if category in all_instances else 0) if all_instances is not None else None
            if mask_count == 0:
                first_lost = "stage1_to_sam3"
            elif asset_count == 0:
                first_lost = "sam3_to_stage3"
            else:
                first_lost = "stage1_category_missing_from_reference"
            missing_assets.append({
                "category": category,
                "mask_instances": mask_count,
                "asset_instances": asset_count,
                "first_lost_stage": first_lost,
            })
        extra_categories = sorted(ref_cats - stage1_set)

    return {
        "stages": stages,
        "transitions": transitions,
        "missing_assets": missing_assets,
        "extra_categories_not_in_stage1": extra_categories,
        "consistent": not missing_assets and all(t["consistent"] for t in transitions.values()),
    }


def reconcile_simulation(graph_nodes, placed_keys=None, settled_keys=None):
    """Compare physics import/settled names with the Stage 5 graph instances."""
    expected = sorted(graph_nodes or [])
    out = {"expected": expected}
    if placed_keys is not None:
        imported = sorted(placed_keys)
        out["imported"] = imported
        out["missing_import"] = sorted(set(expected) - set(imported))
        out["unexpected_import"] = sorted(set(imported) - set(expected))
        out["import_consistent"] = set(expected) == set(imported)
    if settled_keys is not None:
        settled = sorted(settled_keys)
        out["settled"] = settled
        out["missing_settled"] = sorted(set(expected) - set(settled))
        out["unexpected_settled"] = sorted(set(settled) - set(expected))
        out["settled_consistent"] = set(expected) == set(settled)
    return out


def glb_node_ids(path):
    """Return mesh node names of a GLB (grid helper excluded)."""
    import trimesh
    scene = trimesh.load(str(path), force="scene", process=False)
    return sorted(name for name in scene.graph.nodes_geometry if name != GRID_NODE)


def glb_footprints(path, names=None):
    """World-space XZ (min, max) footprints of named GLB nodes."""
    import trimesh
    scene = trimesh.load(str(path), force="scene", process=False)
    wanted = set(names) if names is not None else {
        name for name in scene.graph.nodes_geometry if name != GRID_NODE}
    out = {}
    for uid in sorted(wanted):
        try:
            transform, geometry = scene.graph.get(uid)
            vertices = trimesh.transform_points(scene.geometry[geometry].vertices, transform)
            xy = vertices[:, [0, 2]]
            out[uid] = (xy.min(axis=0).tolist(), xy.max(axis=0).tolist())
        except Exception:
            continue
    return out


def write_json(path, data):
    target = Path(path)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
