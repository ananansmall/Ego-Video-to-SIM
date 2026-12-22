"""Stage 5 bridge. Run MobRT in a separate interpreter to isolate its dependencies."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def _floor_only(mapping):
    """Return whether every reported support is the floor."""
    return bool(mapping) and all(parent == "floor" for parent in mapping.values())


def request_support(work, names, masks, colors):
    from PIL import Image
    from tools.infer_relations_scene_graph import create_labeled_frame_image
    from tools.sensenova_client import SenseNovaClient

    visible = {}
    for uid in names:
        category, index = uid.rsplit("_", 1)
        for entry in masks[category][int(index)]:
            i = int(entry["frame_id"])
            if 0 <= i < len(colors) and np.any(entry.get("mask")):
                visible.setdefault(i, set()).add(uid)
    client = SenseNovaClient(model="sensenova-6.8-flash")
    used = set()

    def select(targets, limit):
        missing = set(targets)
        frames = []
        while missing and len(frames) < limit:
            candidates = [i for i in visible if i not in used and visible[i] & missing]
            if not candidates:
                break
            i = max(candidates, key=lambda j: (len(missing & visible[j]), len(visible[j]), -j))
            used.add(i)
            seen = visible[i]
            image = create_labeled_frame_image(colors[i], sorted(seen), masks, i)
            path = work / f"scene_{i}.png"
            Image.fromarray(image).save(path)
            frames.append(str(path))
            missing -= seen
        return frames, missing

    def ask(label, targets, frames):
        prompt = ("Return only a JSON object. For each requested ID, identify its direct "
                  "physical support at first visible placement, before manipulation. "
                  "Use only an allowed instance ID, floor or unknown. No self edges. "
                  "Floor means the actual room floor. A table, countertop or other raised "
                  "surface is never the floor. If its supporting instance is absent from "
                  "the allowed IDs, use unknown. Check visible object-on-object contacts. "
                  "Worn objects, hand-held objects without surface contact, or insufficient "
                  "evidence: unknown. Allowed instances: " + json.dumps(sorted(names))
                  + ". Return exactly these keys: " + json.dumps(sorted(targets)))
        try:
            text = client.query_raw(prompt, image_paths=frames,
                                    params={"max_tokens": 2048, "answer_only": True})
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

    frames, missing = select(names, 4)
    if missing or not frames:
        raise ValueError(f"No labeled evidence for {sorted(missing)}")
    mapping = dict.fromkeys(names, "unknown")
    mapping.update(ask("support", names, frames))
    bad = issues(mapping)
    floor_only_before = _floor_only(mapping)
    if floor_only_before:
        bad.update(mapping)
    review_requested = False
    if bad:
        extra, unseen = select(bad, 2)
        if extra:
            review_requested = True
            mapping.update(ask("review", bad - unseen, extra))
    unresolved = issues(mapping)
    floor_only_after = _floor_only(mapping)
    (work / "support_check.json").write_text(json.dumps({
        "flagged": sorted(bad), "unresolved": sorted(unresolved),
        "floor_only_initial": floor_only_before,
        "additional_review_requested": review_requested,
        "floor_only_final": floor_only_after,
        "horizontal_tolerance_m": 0.01}, indent=2))
    for uid in unresolved:
        mapping[uid] = "unknown"
    path = work / "support_map.json"
    path.write_text(json.dumps(mapping, indent=2, sort_keys=True))
    if floor_only_after:
        raise ValueError("All supports reported as floor; no object support edges. "
                         "Check the observed support surfaces and available instance IDs.")
    return path


def run(output, instances, masks, colors, relation_map=None):
    root = Path(output).resolve()
    work = Path(tempfile.mkdtemp(prefix="a03-", dir=root))
    nodes = {f"{cat}_{i}": item for cat, group in instances.items()
             for i, item in enumerate(group)}
    if relation_map is None:
        relation_map = request_support(work, nodes, masks, colors)
    solver = Path(__file__).with_name("mobrt_a03.py")
    mobrt = Path(os.environ.get("MOBRT_ROOT", solver.resolve().parents[2] /
                                "simulation_generation" / "MobRT"))
    subprocess.run([os.environ.get("SCENE_PYTHON") or sys.executable, str(solver),
                    str(root / "final_scene_basic.glb"), str(work), str(relation_map),
                    "--mobrt", str(mobrt)], check=True, timeout=600)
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
    record = dict(status="partial" if unresolved else "success", unresolved=unresolved,
                  refined_relations=relations, scene_graph_objects=objects,
                  inference_details=dict(solver="MobRT A03", evidence=work.name))
    (root / "relations_scene_graph.json").write_text(json.dumps(record, indent=2))
    shutil.copyfile(work / "final_scene_mobrt_a03.glb", root / "final_scene_stage5.glb")
    return relations
