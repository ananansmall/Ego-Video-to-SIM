"""Recover this run's post-dedup masks without repeating SAM3 inference."""

import hashlib
import json
import pickle
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from src import sg_deduplication as dedup


class Overlap:
    def __init__(self):
        self.bounds = {}
        self.trees = {}
        self.thresholds = {}

    def box(self, points):
        key = id(points)
        if key not in self.bounds:
            self.bounds[key] = points.min(axis=0), points.max(axis=0)
        return self.bounds[key]

    def tree(self, points):
        key = id(points)
        if key not in self.trees:
            self.trees[key] = cKDTree(points)
        return self.trees[key]

    def __call__(self, source, target):
        source_min, source_max = self.box(source)
        target_min, target_max = self.box(target)
        if np.any(source_min > target_max) or np.any(target_min > source_max):
            return 0.

        key = id(source)
        if key not in self.thresholds:
            neighbors = self.tree(source).query(source, k=2, workers=4)[0][:, 1]
            self.thresholds[key] = 3. * neighbors.mean()
        threshold = self.thresholds[key]
        distances = self.tree(target).query(source, distance_upper_bound=threshold, workers=4)[0]
        return float(np.mean(distances < threshold))


def main(attempt, raw_map, out):
    run = attempt / "ras_gpu03_full"
    stage1 = attempt / "ras_gpu03_clip_relations" / "scene_file-004_stage1.json"
    cache = run / "_pre_dedup_masks.pkl"
    expected_path = run / "optimal_frames" / "instance_visibility.json"
    with cache.open("rb") as stream:
        original = pickle.load(stream)
    with np.load(raw_map, allow_pickle=False) as raw:
        conf = raw["confidence"]

    started = perf_counter()
    # Keep the original candidate builder, merge ordering and masks. Reuse the
    # immutable point-cloud search structures only during this call.
    dedup.get_overlap_ratio = Overlap()
    masks = dedup.cross_category_deduplicate(original["all_masks"], original["world_points"], conf)
    whitelist = json.loads(stage1.read_text())
    masks = {key: value for key, value in masks.items() if key in whitelist}
    visible = {category: {str(i): sorted(row["frame_id"] for row in instance)
                         for i, instance in enumerate(instances)}
               for category, instances in masks.items()}
    if visible != json.loads(expected_path.read_text()):
        raise RuntimeError("Recovered mask inventory or per-instance visibility differs from original full Stage2")

    out.mkdir(parents=True, exist_ok=True)
    with (out / "dedup_masks.pkl").open("wb") as stream:
        pickle.dump(masks, stream, protocol=5)
    with cache.open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    info = dict(elapsed_s=perf_counter() - started, count=sum(map(len, masks.values())),
                source_sha256=source_sha, source_cache=str(cache), source_raw_map=str(raw_map),
                original_visibility_path=str(expected_path), original_visibility_match=True)
    (out / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main(*(Path(value) for value in sys.argv[1:]))
