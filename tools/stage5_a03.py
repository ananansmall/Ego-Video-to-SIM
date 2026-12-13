"""Stage 5 bridge. Run MobRT in a separate interpreter to isolate its dependencies."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def request_votes(work, names, masks, colors):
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
    missing = set(names)
    images = []
    while missing and len(images) < 4 and visible:
        i = max(visible, key=lambda j: (len(missing & visible[j]), -j))
        seen = visible.pop(i)
        if not missing & seen:
            break
        image = create_labeled_frame_image(colors[i], sorted(seen), masks, i)
        path = work / f"scene_{i}.png"
        Image.fromarray(image).save(path)
        images.append(str(path))
        missing -= seen
    if missing:
        raise ValueError(f"No labeled evidence for {sorted(missing)}")
    client = SenseNovaClient(model="sensenova-6.8-flash")
    prompt = ("Return only a JSON object mapping every listed instance ID to its "
              "direct physical support ID, floor or unknown. No self edges. "
              "Objects worn on a person's body (watch, bracelet, ring, glove) are not "
              "supported by any scene object: map them to unknown. Objects only held "
              "in a hand with no supporting surface: unknown. IDs: "
              + json.dumps(sorted(names)))
    votes = []
    for i in range(2):
        try:
            text = client.query_raw(prompt, image_paths=images,
                                    params={"max_tokens": 2048, "answer_only": True})
        finally:
            (work / f"vote{i}.meta.json").write_text(
                json.dumps(client.last_response_metadata, indent=2))
        path = work / f"vote{i}.txt"
        path.write_text(text)
        votes.append(path)
    return votes


def run(output, instances, masks, colors, votes=None):
    root = Path(output).resolve()
    work = Path(tempfile.mkdtemp(prefix="a03-", dir=root))
    nodes = {f"{cat}_{i}": item for cat, group in instances.items()
             for i, item in enumerate(group)}
    if votes is None:
        votes = request_votes(work, nodes, masks, colors)
    solver = Path(__file__).with_name("mobrt_a03.py")
    mobrt = Path(os.environ.get("MOBRT_ROOT", solver.resolve().parents[2] /
                                "simulation_generation" / "MobRT"))
    subprocess.run([os.environ.get("SCENE_PYTHON") or sys.executable, str(solver),
                    str(root / "final_scene_basic.glb"), str(work), *map(str, votes),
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
