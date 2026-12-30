"""Stage 5 bridge. Run MobRT in a separate interpreter to isolate its dependencies."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from tools import support_integrity


def _floor_only(mapping):
    """Return whether every reported support is the floor."""
    return bool(mapping) and all(parent == "floor" for parent in mapping.values())


def support_prompt(names, targets):
    return (
        "Each pair is the original photo followed by the same labeled view. "
        "Use the original to identify whole furniture and its top surface, labels only "
        "for matching. Return only a JSON object mapping each requested ID to the direct "
        "physical support at first visible placement before manipulation. "
        "The allowed list defines which IDs exist, even when labels are hidden. "
        "Allowed instances: " + json.dumps(sorted(names))
        + ". A drawer front or handle does not represent the supporting furniture. "
        "For items on top of furniture use the whole unit ID. For attached parts "
        "use unknown because a fixed joint is not a resting surface. If the visible support is absent from the list, "
        "use missing:<short English noun>, never another nearby object. "
        "Floor is always available for actual ground contact, never for raised surfaces. "
        "Use unknown for worn or held objects without surface contact or insufficient evidence. "
        "Return exactly these keys: " + json.dumps(sorted(targets))
        + ". Check every value. No object can support itself. For furniture itself "
        "identify what is below it, using floor for a floor-standing unit.")


def _support_review_flags(mapping, footprints):
    """Request a second view for suspect edges. AABB size alone cannot reject them."""
    flags = {}
    for uid, parent in mapping.items():
        if uid not in footprints or parent not in footprints or parent == uid:
            continue
        child_size = np.subtract(footprints[uid][1], footprints[uid][0])
        parent_size = np.subtract(footprints[parent][1], footprints[parent][0])
        reasons = []
        # A corner intersection alone is weak evidence of a resting surface.
        lo, hi = footprints[uid]
        plo, phi = footprints[parent]
        common = np.maximum(0., np.minimum(hi, phi) - np.maximum(lo, plo))
        if np.prod(child_size) > 0 and np.prod(common) < .35 * np.prod(child_size):
            reasons.append("weak_child_footprint_overlap")
        if parent.rsplit("_", 1)[0].lower() in {"drawer", "door", "handle"}:
            reasons.append("possible_part_as_support")
        if np.prod(child_size) > 1.5 * np.prod(parent_size):
            reasons.append("child_footprint_larger_than_support")
        if uid.rsplit("_", 1)[0].lower() in {"drawer", "door", "handle"}:
            reasons.append("possible_attached_part")
        if reasons:
            flags[uid] = {"parent": parent, "reasons": reasons}
    return flags


def _support_views(visible, anchors, targets, limit, exclude=()):
    """Cover the requested IDs first, then use spare pairs for their initial poses."""
    targets = set(targets)
    missing = targets.copy()
    chosen = []
    available = set(visible).difference(exclude)
    while available and len(chosen) < limit:
        remaining = {uid for uid in targets if anchors.get(uid) not in chosen}
        def score(i):
            return (len(visible[i] & missing),
                    sum(anchors.get(uid) == i for uid in visible[i] & remaining),
                    len(visible[i] & targets), -i)
        index = max(available, key=score)
        if not any(score(index)[:2]):
            break
        chosen.append(index)
        available.remove(index)
        missing -= visible[index]
    return sorted(chosen), missing


def pack_support_masks(masks):
    """Retain post-deduplication binary masks in instance order for relation replay."""
    import zlib
    def pack(row):
        mask = np.asarray(row["mask"]) > 0
        return int(row["frame_id"]), mask.shape, zlib.compress(np.packbits(mask).tobytes(), 1)
    return {cat: [[pack(row) for row in group if row.get("mask") is not None]
                  for group in groups] for cat, groups in masks.items()}


def unpack_support_masks(packed):
    import zlib
    def unpack(row):
        frame, shape, blob = row
        bits = np.frombuffer(zlib.decompress(blob), dtype=np.uint8)
        count = int(np.prod(shape))
        if len(bits) != (count + 7) // 8:
            raise ValueError("Invalid packed support mask size")
        return {"frame_id": frame, "mask": np.unpackbits(bits, count=count).reshape(shape).astype(bool)}
    return {cat: [[unpack(row) for row in group] for group in groups]
            for cat, groups in packed.items()}


def _pick_limits(names, interactions):
    """The earliest pickup window is a conservative cutoff, not confirmed contact."""
    limits = {}
    for row in interactions or ():
        if not isinstance(row, dict):
            continue
        uid = str(row.get("instance_name", ""))
        category, sep, idx = uid.rpartition("_inst")
        if sep and idx.isdigit():
            uid = f"{category}_{int(idx)}"
        if uid not in names:
            continue
        window = row.get("pick_window")
        values = [row.get("pick_frame")]
        if isinstance(window, (list, tuple)) and window:
            values.append(window[0])
        for value in values:
            if isinstance(value, (int, float)) and np.isfinite(value) and value >= 0:
                limits[uid] = min(int(value), limits.get(uid, int(value)))
    return limits


def _placement_groups(targets, indices, visible, limits, source_frames):
    """Never mix later views into a moving object's placement request."""
    groups = {}
    for uid in sorted(targets):
        ids = tuple(i for i in sorted(set(indices)) if uid not in limits or
                    (source_frames is not None and source_frames[i] < limits[uid]))
        # Scene-wide coverage often spends all but one view after the pickup.
        # Supplement only the moving target, never its post-grasp context.
        if uid in limits and source_frames is not None:
            early = sorted(i for i, seen in visible.items()
                           if uid in seen and source_frames[i] < limits[uid])
            if early:
                ids = tuple(sorted(set(early[:2] + [i for i in ids if uid in visible[i]]))[:4])
        if not any(uid in visible[i] for i in ids):
            ids = ()
        groups.setdefault(ids, set()).add(uid)
    return groups


def request_support(work, names, masks, colors, *, source_frames=None, interactions=None, prior=None):
    from PIL import Image
    from tools.infer_relations_scene_graph import create_labeled_frame_image
    from tools.sensenova_client import SenseNovaClient

    visible, areas = {}, {}
    for uid in names:
        category, index = uid.rsplit("_", 1)
        for entry in masks[category][int(index)]:
            i = int(entry["frame_id"])
            if 0 <= i < len(colors) and np.any(entry.get("mask")):
                visible.setdefault(i, set()).add(uid)
                areas[uid, i] = int(np.count_nonzero(np.asarray(entry["mask"]) > .5))
    client = None
    anchors = {}
    for uid in names:
        item = names[uid] if isinstance(names, dict) else None
        record = item.get("first_observation_anchor") if isinstance(item, dict) else None
        frame = record.get("frame_id") if isinstance(record, dict) else None
        if frame is not None and uid in visible.get(int(frame), ()):
            anchors[uid] = int(frame)
        else:
            anchors[uid] = min((i for i in visible if uid in visible[i]), default=None)

    def evidence(indices):
        paths = []
        for i in sorted(set(indices)):
            path = work / f"scene_{i}.png"
            original = work / f"original_{i}.png"
            if not path.exists() or not original.exists():
                image = create_labeled_frame_image(colors[i], sorted(visible[i]), masks, i)
                Image.fromarray(image).save(path)
                Image.fromarray(colors[i]).save(original)
            paths.extend((str(original), str(path)))
        return paths

    limits = _pick_limits(names, interactions)
    if source_frames is not None:
        source_frames = [int(f) for f in source_frames]
        if (len(source_frames) != len(colors) or any(i < 0 for i in source_frames)
                or any(b <= a for a, b in zip(source_frames, source_frames[1:]))):
            raise ValueError("Invalid source frame mapping for Stage 5")
    shown = {uid: set() for uid in names}
    blocked = set()
    def ask(label, targets, indices, flags=None):
        result = {}
        groups = _placement_groups(targets, indices, visible, limits, source_frames)
        for n, (ids, group) in enumerate(groups.items()):
            if not ids:
                blocked.update(group)
                continue
            for uid in group:
                shown[uid].update(ids)
            tag = label if n == 0 else f"{label}_{n}"
            result.update(ask_group(tag, group, ids, {k: v for k, v in (flags or {}).items() if k in group}))
        return result

    def ask_group(label, targets, indices, flags=None):
        nonlocal client
        if client is None:
            client = SenseNovaClient(model="sensenova-6.8-flash")
        frames = evidence(indices)
        prompt = support_prompt(names, targets)
        prompt += (" Pairs are in sample order " + json.dumps(sorted(set(indices)))
                   + ". Earliest placement evidence by ID: "
                   + json.dumps({uid: anchors[uid] for uid in sorted(targets)})
                   + ". Preserve the original placement. Later views may clarify identity "
                   "but must not replace a pre-grasp support with a post-move one. "
                   "If the only view shows a held object, use unknown.")
        if set(targets) & set(limits):
            prompt += (" For each manipulated object, trace its bottom contact in the FIRST "
                       "clear photo. Compare adjacent furniture by surface texture, edge and "
                       "position. Category names may be wrong. Never choose a nearby table "
                       "solely because of its name or a bounding box overlap. A cap on a "
                       "bottle is not a loose cap. If two possible surfaces cannot be "
                       "distinguished, return unknown. Ignore the later destination.")
        if flags:
            prompt += (" Check these uncertain links against the original view: "
                       + json.dumps(flags, sort_keys=True)
                       + ". An attached drawer or door is not a loose object on a tabletop. "
                       "If attached, mislabelled or not visibly resting on another object, "
                       "use unknown. Do not invent a floor contact.")
        try:
            text = client.query_raw(prompt, image_paths=frames,
                                    params={"max_tokens": 2048, "answer_only": True, "temperature": 0})
        finally:
            meta = dict(client.last_response_metadata, targets=sorted(targets),
                        frames=[Path(f).name for f in frames])
            (work / f"{label}.meta.json").write_text(json.dumps(meta, indent=2))
        (work / f"{label}.txt").write_text(text)
        raw = text.strip()
        if raw.startswith("```") and raw.endswith("```"):
            raw = raw[3:-3].strip().removeprefix("json").strip()
        result = json.loads(raw)
        if not isinstance(result, dict) or set(result) - set(targets):
            raise ValueError(f"Unexpected keys in {label}")
        # Reserved words describe states, never missing furniture.
        for uid, value in result.items():
            if not isinstance(value, str):
                result[uid] = "unknown"
            elif value.startswith("missing:"):
                hint = value[8:].strip().lower()
                result[uid] = ("unknown" if hint in {"", "floor", "unknown", "ground"}
                               else "missing:" + hint)
        return result

    # The basic GLB is Y-up. Compare world-space XZ footprints, not local vertices.
    import trimesh
    scene = trimesh.load(str(work.parent / "final_scene_basic.glb"), force="scene", process=False)
    footprints = {}
    for uid in names:
        transform, geometry = scene.graph.get(uid)
        vertices = trimesh.transform_points(scene.geometry[geometry].vertices, transform)
        xy = vertices[:, [0, 2]]
        footprints[uid] = (xy.min(axis=0), xy.max(axis=0))

    def issues(mapping):
        bad = set()
        for uid in mapping:
            chain = []
            node = uid
            while node in mapping:
                if node in chain:
                    bad.update(chain[chain.index(node):])
                    break
                chain.append(node)
                parent = mapping[node]
                if parent == "floor":
                    break
                if not isinstance(parent, str) or parent not in mapping:
                    bad.add(node)
                    break
                lo, hi = footprints[node]
                plo, phi = footprints[parent]
                if np.any(np.maximum(lo, plo) > np.minimum(hi, phi) + 0.01):
                    bad.add(node)
                node = parent
        return bad

    eligible = {i: {uid for uid in seen if uid not in limits or
                    (source_frames is not None and source_frames[i] < limits[uid])}
                for i, seen in visible.items()}
    no_initial = set(limits) - set().union(*eligible.values())
    for uid in limits:
        if uid not in eligible.get(anchors[uid], ()):
            anchors[uid] = min((i for i in eligible if uid in eligible[i]), default=None)
    blocked.update(no_initial)
    frames, missing = _support_views(eligible, anchors, set(names) - no_initial, 4)
    mapping = dict.fromkeys(names, "unknown")
    if prior is None:
        covered = set(names) - no_initial - missing
        if covered:
            mapping.update(ask("support", covered, frames))
    else:
        if not isinstance(prior, dict) or set(prior) != set(names) or not all(
                isinstance(x, str) for x in prior.values()):
            raise ValueError("Expected one direct parent string per Stage 3 instance")
        mapping.update(prior)
        frames = []  # No first-pass images sent in this invocation.
    initial_mapping = dict(mapping)
    bad = issues(mapping)
    review_flags = _support_review_flags(mapping, footprints)
    bad.update(review_flags)
    floor_only_before = _floor_only(mapping)
    if floor_only_before:
        bad.update(mapping)
    # Only explicit missing furniture hints skip repeat queries. Invalid IDs need review.
    missing_asset_children = {
        uid for uid, parent in mapping.items()
        if isinstance(parent, str) and parent.startswith("missing:") and parent[8:].strip()
    }
    manual = {k.strip() for k in os.getenv("RAS_SUPPORT_REVIEW_IDS", "").split(",") if k.strip()}
    if manual - set(names):
        raise ValueError(f"Unrecognized review IDs: {sorted(manual - set(names))}")
    review_targets = (set(bad) | manual) - missing_asset_children - no_initial
    requested, review_frames, omitted = set(), [], set()
    review_log = {}
    # One targeted request per distinct evidence set. Do not re-truncate to
    # earliest frames in _placement_groups: the largest view may be much later.
    batches = {}
    for uid in sorted(review_targets):
        valid = sorted(i for i, seen in eligible.items() if uid in seen and areas[uid, i] > 0)
        if not valid:
            review_log[uid] = {"reason": "no_eligible_mask"}
            continue
        first = anchors[uid] if anchors[uid] in valid else valid[0]
        largest = max(valid, key=lambda i: (areas[uid, i], -i))
        selected = {first, largest}
        fresh = set(valid) - shown[uid]
        if not fresh:
            review_log[uid] = {"reason": "no_new_view", "eligible": valid}
            continue
        # Prefer new views with context, then temporal separation, not just area.
        while len(selected) < 4 and fresh - selected:
            pool = fresh - selected
            peak = max(areas[uid, i] for i in pool)
            selected.add(max(pool, key=lambda i: (
                areas[uid, i] >= .35 * peak,
                len(visible[i] - {uid}) > 0,
                min(abs(i-j) for j in selected), areas[uid, i], -i)))
        ids = tuple(sorted(selected))
        batches.setdefault(ids, set()).add(uid)
        review_log[uid] = {"anchor": first, "largest": largest,
                           "samples": list(ids), "area_px": [areas[uid,i] for i in ids]}
    for n, (ids, group) in enumerate(batches.items()):
        requested.update(group)
        review_frames = sorted(set(review_frames).union(ids))
        for uid in group:
            shown[uid].update(ids)
        flags = {uid: review_flags.get(uid, "Check initial bottom contact and direct parent")
                 for uid in group}
        answer = ask_group(f"review_{n}", group, ids, flags)
        omitted.update(group - set(answer))
        for uid in group:
            mapping[uid] = answer.get(uid, "unknown")
            review_log[uid]["answer"] = mapping[uid]
    unresolved = issues(mapping)
    floor_only_after = _floor_only(mapping)
    raw_mapping = dict(mapping)
    raw_analysis = support_integrity.analyze_support_map(
        raw_mapping, node_ids=names, footprints=footprints, tol=0.01)
    # Account for descendants of invalid geometry as well as missing parents.
    for uid in unresolved:
        mapping[uid] = "unknown"
    affected = support_integrity.analyze_support_map(mapping, node_ids=names)
    path = work / "support_map.json"
    path.write_text(json.dumps(mapping, indent=2, sort_keys=True))
    if raw_mapping != mapping:
        (work / "support_raw_map.json").write_text(
            json.dumps(raw_mapping, indent=2, sort_keys=True))
    (work / "support_check.json").write_text(json.dumps({
        "prior_supplied": prior is not None,
        "targeted_views": review_log,
        "flagged": sorted(bad), "unresolved": sorted(unresolved),
        "initial_geometry_review": review_flags,
        "remaining_geometry_warnings": _support_review_flags(mapping, footprints),
        "floor_only_initial": floor_only_before,
        "additional_review_requested": bool(requested),
        "raw_after_review": raw_mapping,
        "unresolved_causes": {
            uid: ("no_pre_pick_evidence" if uid in blocked else
                  "footprint_conflict" if any(c["instance"] == uid for c in raw_analysis["geometric_conflicts"]) else
                  "missing_asset" if str(raw_mapping.get(uid)).startswith("missing:") else
                  "no_direct_support" if raw_mapping.get(uid) == "unknown" else "invalid_support_chain")
            for uid in sorted(unresolved)},
        "source_frames_by_target": {
            uid: [source_frames[i] for i in sorted(ids)] for uid, ids in shown.items()
        } if source_frames is not None else None,
        "initial_mapping": initial_mapping,
        "anchor_sample_frames": anchors,
        "initial_sample_frames": frames,
        "review_sample_frames": review_frames,
        "review_without_extra_view": sorted(review_targets - requested),
        "review_omitted": sorted(omitted),
        "pick_cutoff_source_frames": limits,
        "no_pre_pick_evidence": sorted(blocked),
        "sample_frames_by_target": {k: sorted(v) for k, v in shown.items()},
        "anchor_not_shown": sorted(uid for uid in names if anchors[uid] not in shown[uid]),
        "floor_only_final": floor_only_after,
        "horizontal_tolerance_m": 0.01,
        "missing_asset_children_skipped_review": sorted(
            missing_asset_children),
        "direct_breaks": raw_analysis["direct_breaks"],
        "affected": affected["unresolved"],
        "cycles": raw_analysis["cycles"],
        "geometric_conflicts": raw_analysis["geometric_conflicts"],
        "missing_references": raw_analysis["missing_references"],
        "chains": raw_analysis["chains"]}, indent=2))
    if floor_only_after:
        raise ValueError("All supports reported as floor; verify the support surfaces and IDs.")
    return path


def _stage1_categories(root, stage1_json=None):
    candidates = []
    if stage1_json:
        candidates.append(Path(stage1_json))
    else:
        candidates = sorted(Path(root).glob("scene_*_stage1.json"))
        if len(candidates) != 1:
            return None
    for candidate in candidates:
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data:
            return sorted(data.keys())
    return None


def _save_instance_observations(work, instances, masks, observations):
    """Use the exact Stage 3 anchor and instance, never the whole room."""
    data = observations or {}
    points, confidence = data.get("world_points"), data.get("world_points_conf")
    samples, audit = {}, {}
    for cat, items in instances.items():
        for idx, item in enumerate(items):
            name = f"{cat}_{idx}"
            anchor = item.get("first_observation_anchor") or {}
            fid = anchor.get("frame_id")
            audit[name] = "missing_anchor_or_map"
            if fid is None or points is None or idx >= len(masks.get(cat, [])):
                continue
            fid = int(fid)
            entries = [e for e in masks[cat][idx] if int(e["frame_id"]) == fid]
            if not 0 <= fid < len(points) or len(entries) != 1:
                continue
            xyz = np.asarray(points[fid])
            mask = np.asarray(entries[0]["mask"]).squeeze() > .5
            if mask.shape != xyz.shape[:2]:
                continue
            valid = mask & np.isfinite(xyz).all(-1)
            if confidence is not None:
                conf = np.asarray(confidence[fid]).squeeze()
                if conf.shape != mask.shape:
                    continue
                valid &= np.isfinite(conf)
                if valid.any():
                    valid &= conf >= np.median(conf[valid])
            y, x = np.nonzero(valid)
            hold = ((x//8 + y//8) % 2) == 0
            obs = xyz[y[hold], x[hold]]
            audit[name] = "insufficient_points"
            if len(obs) >= 64:
                samples[name] = obs[::max(1, (len(obs)+1023)//1024)]
                audit[name] = {"frame": fid, "points": len(samples[name])}
    support_integrity.write_json(work / "anchor_sources.json", audit)
    if samples:
        np.savez(work / "instance_anchors.npz", **samples)


def run(output, instances, masks, colors, relation_map=None, stage1_json=None, *, source_frames=None, interactions=None, observations=None):
    root = Path(output).resolve()
    work = Path(tempfile.mkdtemp(prefix="a03-", dir=root))
    nodes = {f"{cat}_{i}": item for cat, group in instances.items()
             for i, item in enumerate(group)}
    if relation_map is not None and os.getenv("RAS_SUPPORT_RECHECK") != "1":
        prior = json.loads(Path(relation_map).read_text())
        if not isinstance(prior, dict) or set(prior) != set(nodes) or not all(
                isinstance(parent, str) for parent in prior.values()):
            raise ValueError("Expected one direct parent string per Stage 3 instance")
        if os.getenv("RAS_SUPPORT_REVIEW_IDS", "").strip():
            raise ValueError("Review IDs would be ignored: set RAS_SUPPORT_RECHECK=1 for multi-view review")
        pending = sorted(k for k, p in prior.items() if p not in nodes and p != "floor")
        if pending:
            print(f"Partial support map: {pending}. No VLM review requested. "
                  "Correct parents or use RAS_SUPPORT_RECHECK=1 before physical acceptance.", flush=True)
    if relation_map is None or os.getenv("RAS_SUPPORT_RECHECK") == "1":
        prior = None if relation_map is None else json.loads(Path(relation_map).read_text())
        relation_map = request_support(work, nodes, masks, colors, source_frames=source_frames,
                                       interactions=interactions, prior=prior)
    stage1_categories, report_map, missing_assets = _audit_inputs(
        root, work, relation_map, stage1_json, instances, masks, nodes)
    fit = {}
    alignment = root / "coordinate_alignment.json"
    floor_verified = (alignment.is_file() and
                      (json.loads(alignment.read_text()).get("floor_alignment_audit") or {}).get("status")
                      == "geometry_consistent")
    use_fit = os.getenv("RAS_FLOOR_FIT", "1" if floor_verified else "0") == "1"
    if use_fit:
        from tools.ground_fix import floor_fit_candidates
        data = observations or {}
        fit = floor_fit_candidates(root / "final_scene_basic.glb",
            json.loads(Path(relation_map).read_text()), masks,
            data.get("world_points"), data.get("world_points_conf"))
    floor_check = {"verified": bool(floor_verified), "enabled": use_fit,
                   "candidates": len(fit), "floor_parents": sorted(
                       k for k, parent in report_map.items() if parent == "floor")}
    from tools.ground_fix import expects_flat_top
    floor_check["required_surfaces"] = [uid for uid in floor_check["floor_parents"]
        if expects_flat_top(uid) or uid in report_map.values()]
    support_integrity.write_json(work / "floor_check.json", floor_check)
    if os.getenv("RAS_REQUIRE_FLOOR_FIT") == "1" and (
            not floor_verified or not use_fit or not floor_check["floor_parents"]
            or set(floor_check["required_surfaces"]) - set(fit)):
        raise ValueError("Missing verified ground or floor fitting evidence; see floor_check.json")
    # Preserve evidence even if the solver times out or has no valid roots.
    support_integrity.write_json(work / "support_integrity.json", {
        "analysis": support_integrity.analyze_support_map(report_map, node_ids=list(nodes)),
        "missing_asset_recheck": missing_assets, "floor_fit": fit})
    if os.getenv("RAS_INSTANCE_REFIT", "1") == "1":
        _save_instance_observations(work, instances, masks, observations)
    solver = Path(__file__).with_name("mobrt_a03.py")
    mobrt = Path(os.environ.get("MOBRT_ROOT", solver.resolve().parents[2] /
                                "simulation_generation" / "MobRT"))
    subprocess.run([os.environ.get("SCENE_PYTHON") or sys.executable, str(solver),
                    str(root / "final_scene_basic.glb"), str(work), str(relation_map),
                    "--mobrt", str(mobrt)], check=True, timeout=1800,
                   env=dict(os.environ, RAS_FLOOR_FIT="1" if use_fit else "0"))
    return _finish(root, work, nodes, instances, masks, stage1_categories, report_map, missing_assets)


def _audit_inputs(root, work, relation_map, stage1_json, instances, masks, nodes):
    stage1_categories = _stage1_categories(root, stage1_json)
    report_map_path = work / "support_raw_map.json"
    if not report_map_path.is_file():
        report_map_path = Path(relation_map)
    report_map = json.loads(report_map_path.read_text(encoding="utf-8"))
    missing_assets = support_integrity.recheck_missing_assets(
        report_map, stage1_categories=stage1_categories, masks=masks,
        all_instances=instances, node_ids=list(nodes))
    return stage1_categories, report_map, missing_assets


def finalize(output, work, instances, masks, stage1_json=None):
    """Resume a completed native solve in a fresh output with pre-solve instances."""
    root, work = Path(output).resolve(), Path(work).resolve()
    if work.parent != root or any((root / name).exists() for name in (
            "final_scene_stage5.glb", "relations_scene_graph.json", "instance_reconciliation.json")):
        raise ValueError("Use a fresh output with a direct A03 evidence subdirectory")
    metrics = json.loads((work / "metrics.json").read_text())
    if metrics["status"] not in ("success", "partial"):
        raise ValueError("Incomplete A03 solve")
    for path, expected in ((root / "final_scene_basic.glb", metrics["input_sha256"]),
                           (work / "support_map.json", metrics["source"][0]),
                           (work / "final_scene_mobrt_a03.glb", metrics["output_sha256"])):
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"A03 evidence mismatch: {path.name}")
    if json.loads((work / "relations.json").read_text())["relations"] != metrics["relation_graph"]:
        raise ValueError("A03 graph mismatch")
    nodes = {f"{cat}_{i}": item for cat, group in instances.items()
             for i, item in enumerate(group)}
    audit = _audit_inputs(root, work, work / "support_map.json", stage1_json, instances, masks, nodes)
    return _finish(root, work, nodes, instances, masks, *audit)


def _finish(root, work, nodes, instances, masks, stage1_categories, report_map, missing_assets):
    transforms = json.loads((work / "transforms_before_after.json").read_text())
    graph = json.loads((work / "relations.json").read_text())["relations"]
    if set(nodes) != set(transforms) or set(nodes) != set(graph):
        raise ValueError("A03 output node mismatch")
    unresolved = sorted(uid for uid, info in graph.items() if info["relation"] == "unresolved")
    if unresolved:
        print(f"Stage 5 PARTIAL: kept Stage 3 poses for unresolved instances {unresolved}", flush=True)
    objects, relations = [], {}
    for uid, item in nodes.items():
        data = transforms[uid]
        delta = np.asarray(data["output_pose_zup"]) @ np.linalg.inv(data["input_pose_zup"])
        item["T"] = delta @ item["T"]
        parent = graph[uid]["parent"]
        relations[uid] = "unknown" if uid in unresolved else "supported by " + parent
        category, index = uid.rsplit("_", 1)
        objects.append(dict(instance=uid, category=category, inst_idx=int(index),
                            relation="unresolved" if uid in unresolved else "support", parent=parent))

    # Cross-stage instance audit and full support-chain report.  The raw map
    # (before unresolved entries become "unknown") keeps missing parents visible.
    footprints = None
    try:
        footprints = support_integrity.glb_footprints(
            root / "final_scene_basic.glb", names=list(nodes))
    except Exception as exc:
        print(f"Stage 5 完整性: 跳过水平投影检查 ({exc})", flush=True)
    analysis = support_integrity.analyze_support_map(
        report_map, node_ids=list(nodes), footprints=footprints, tol=0.01)
    basic_nodes = final_nodes = None
    try:
        basic_nodes = support_integrity.glb_node_ids(root / "final_scene_basic.glb")
    except Exception as exc:
        print(f"Stage 5 清点: 无法读取 basic GLB 节点 ({exc})", flush=True)
    try:
        final_nodes = support_integrity.glb_node_ids(work / "final_scene_mobrt_a03.glb")
    except Exception as exc:
        print(f"Stage 5 清点: 无法读取 stage5 GLB 节点 ({exc})", flush=True)
    reconciliation = support_integrity.reconcile_instances(
        stage1_categories=stage1_categories, masks=masks, all_instances=instances,
        basic_glb_nodes=basic_nodes, graph_nodes=sorted(graph),
        final_glb_nodes=final_nodes)
    support_integrity.write_json(work / "support_integrity.json", {
        "analysis": analysis, "missing_asset_recheck": missing_assets,
        "floor_fit": json.loads((work / "metrics.json").read_text()).get("floor_fit", {})})
    support_integrity.write_json(root / "instance_reconciliation.json", reconciliation)
    if missing_assets:
        print("Stage 5 缺失资产回查: " + json.dumps(missing_assets, ensure_ascii=False), flush=True)
    if analysis["direct_breaks"]:
        print("Stage 5 支撑链断点: " + json.dumps(analysis["direct_breaks"], ensure_ascii=False), flush=True)
    if not reconciliation["consistent"]:
        print("Stage 5 实例清点不一致: " + json.dumps(reconciliation["transitions"], ensure_ascii=False), flush=True)

    # Carry unresolved visual evidence through export, including supplied relation maps.
    check_path = work / "support_check.json"
    check = json.loads(check_path.read_text()) if check_path.is_file() else {}
    warnings = _support_review_flags(report_map, footprints) if footprints is not None else None
    floor_fit = json.loads((work / "metrics.json").read_text()).get("floor_fit", {})
    pending = {name: row.get("reason", row.get("status")) for name, row in floor_fit.items()
               if row.get("status") not in {"candidate", "keep_supported"}}
    clearance = json.loads((work / "metrics.json").read_text()).get("floor_clearance")
    seats = json.loads((work / "metrics.json").read_text()).get("seat_audit", {})
    for name, seat in seats.items():
        if seat["status"] == "review":
            pending[name] = seat.get("reason", "floor_support_unverified")
    if clearance and (not clearance["complete"] or clearance["unresolved"]):
        pending["floor_clearance"] = clearance.get("stop", clearance["unresolved"])
    # Verify actual exported geometry independently of the chosen pose.
    surface_audit = {}
    if floor_fit:
        from tools.ground_fix import _horizontal_furniture_top
        import trimesh
        exported = trimesh.load(str(work / "final_scene_mobrt_a03.glb"), force="scene", process=False)
        for name, row in floor_fit.items():
            if not row.get("flat_top_expected"):
                continue
            matrix, key = exported.graph.get(name)
            mesh = exported.geometry[key]
            xyz = trimesh.transform_points(mesh.vertices, matrix)[:, [0, 2, 1]]
            xyz[:, 1] *= -1
            normal = _horizontal_furniture_top(xyz, mesh.faces)
            angle = None if normal is None else float(np.degrees(np.arccos(np.clip(normal[2], -1., 1.))))
            low = float(xyz[:, 2].min())
            surface_audit[name] = dict(initial_deg=row.get("initial_top_deg"), exported_deg=angle,
                                       minimum_z=low, fit_status=row["status"])
            if angle is None or not np.isfinite(angle) or angle > 1.0:
                pending[name] = "export_top_unverified_or_tilted"
            elif not np.isfinite(low) or abs(low) > 1e-4:
                pending[name] = "export_floor_gap"
    cloud = json.loads((work / "metrics.json").read_text()).get("instance_fit", {})
    regressions = sorted(k for k, row in cloud.items() if row.get("review"))
    floor_path = work / "floor_check.json"
    floor_check = json.loads(floor_path.read_text()) if floor_path.is_file() else {}
    if not floor_check.get("verified") or not floor_check.get("enabled"):
        pending["floor_evidence"] = "unverified_or_disabled"
    for uid in floor_check.get("floor_parents", []):
        if uid in floor_check.get("required_surfaces", []):
            if uid not in floor_fit:
                pending[uid] = "missing_floor_fit"
        elif uid not in seats:
            pending[uid] = "missing_leaf_seat_audit"
    record = dict(status="partial" if unresolved or regressions or pending else "success", unresolved=unresolved,
                  refined_relations=relations, scene_graph_objects=objects,
                  inference_details=dict(solver="MobRT A03", evidence=work.name),
                  integrity=dict(
                      gravity_leveled_supports=[name for name, row in floor_fit.items()
                          if row.get("method") == "level_top" and "rotation" in row],
                      seat_audit=seats, floor_clearance=clearance, floor_fit_checked=bool(floor_fit), floor_surface_audit=surface_audit,
                      instance_fit=cloud, instance_fit_review=regressions,
                      floor_fit_review=pending,
                      geometry_review_warnings=warnings,
                      anchor_not_shown=check.get("anchor_not_shown"),
                      review_omitted=check.get("review_omitted"),
                      direct_breaks=analysis["direct_breaks"],
                      affected=sorted(set(unresolved) | set(analysis["unresolved"])),
                      missing_assets=missing_assets,
                      instance_reconciliation_consistent=reconciliation["consistent"],
                      support_integrity=str((work / "support_integrity.json").relative_to(root)),
                      instance_reconciliation="instance_reconciliation.json"))
    (root / "relations_scene_graph.json").write_text(json.dumps(record, indent=2))
    shutil.copyfile(work / "final_scene_mobrt_a03.glb", root / "final_scene_stage5.glb")
    return relations
