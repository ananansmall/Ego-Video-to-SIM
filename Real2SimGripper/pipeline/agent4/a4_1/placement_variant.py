"""Create a derived single-placement R1 package from a checked parent execution."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline.validate_mobile_suite import digest, verify_geometry


def build(case, evidence, shift_mm, out):
    start = perf_counter()
    suite = json.loads((ROOT / "configs/mobile/mobile_suite.json").read_text())
    spec = suite["cases"][case]
    parent = (ROOT / spec["package"]).resolve()
    out = out.resolve()
    if out.exists() or out == parent or parent in out.parents:
        raise ValueError("Choose a new output package outside the parent")
    local = np.asarray(shift_mm, dtype=float)
    if local.shape != (2,) or not np.all(np.isfinite(local)):
        raise ValueError("Expected two finite support-local offsets in millimetres")
    receipt = json.loads((evidence / "compose.identity.json").read_text())["inputs"]
    trace_path = evidence / "multicontact_trace.npz"
    identity = spec["sha256"]
    verify_geometry(parent, spec["geometry_assets_sha256"])
    for key, name in (("geometry", "geometry.json"), ("pair", "paired_targets.npz")):
        if digest(parent / name) != identity[key] or receipt["package"]["files"][name]["sha256"] != identity[key]:
            raise ValueError(f"Parent {key} identity mismatch")
    trace_sha = digest(trace_path)
    if trace_sha != receipt["trace"]["sha256"] or receipt["video"]["sha256"] != identity["video"]:
        raise ValueError("Parent trace or source video identity mismatch")
    geom = json.loads((parent / "geometry.json").read_text())
    with np.load(parent / "paired_targets.npz", allow_pickle=False) as z:
        pair = dict(z)
    frames = pair["src_frames"]
    if "T_world_pad_left" in pair or len(set(pair["object_ids"].astype(str))) != 1:
        raise ValueError("This experiment covers one object and one commanded hand")
    with np.load(trace_path, allow_pickle=False) as t:
        if str(t["loaded_pair_sha256"]) != identity["pair"]:
            raise ValueError("The parent executor loaded a different pair")
        auth = t["release_event_indices"]
        if len(auth) != 1 or np.any(t["regrasp_contact"]):
            raise ValueError("Expected one verified placement; use the multi-station fixture for regrasp")
        a = int(auth[0])
        ids = t["source_frames"]
        support = str(t["support_ids"][a])
        opened = np.flatnonzero(t["measured_opening"][a:])
        if not len(opened) or not np.all(t["support_ids"][a:a + opened[0] + 1] == support):
            raise ValueError("Missing measured opening on the authorized support")
        carrying = np.flatnonzero(t["transport_confirmed_rows"][:a])
        if not len(carrying):
            raise ValueError("Missing measured carry interval")
        begin = int(carrying[0])
        lowering = np.flatnonzero(t["carry_lower_started_rows"][begin:a + 1])
        if not len(lowering):
            raise ValueError("Missing start of lowering")
        stop = begin + int(lowering[0])
        first, last = int(ids[begin]), int(ids[stop])
    if not frames[0] <= first < last <= frames[-1] or np.any(np.diff(frames) <= 0):
        raise ValueError("Carry anchors fall outside the strictly ordered source timeline")
    yaw = geom["supports"][support].get("yaw", 0.)
    co, si = np.cos(yaw), np.sin(yaw)
    delta = np.array([co * local[0] - si * local[1], si * local[0] + co * local[1], 0.]) / 1000
    progress = np.clip((frames.astype(float) - first) / (last - first), 0., 1.)
    offset = (progress**2 * (3 - 2 * progress))[:, None] * delta
    relative_grasp = np.linalg.solve(pair["T_world_object"], pair["T_world_pad"])
    pose_keys = [k for k in ("T_world_object", "T_world_pad", "T_world_gripper", "T_world_pad_retarget") if k in pair]
    for key in pose_keys:
        pair[key][:, :3, 3] += offset
    if not np.allclose(np.linalg.solve(pair["T_world_object"], pair["T_world_pad"]), relative_grasp, rtol=0, atol=1e-7):
        raise ValueError("Derived targets changed the object-relative grasp")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        package = Path(staging) / "package"
        shutil.copytree(parent, package)
        if np.any(local):
            np.savez_compressed(package / "paired_targets.npz", **pair)
        new_sha = digest(package / "paired_targets.npz")
        manifest_path = package / "agile_pair_manifest.json"
        if manifest_path.is_file() and np.any(local):
            manifest = json.loads(manifest_path.read_text())
            if manifest["pair_sha256"] != identity["pair"]:
                raise ValueError("Parent AGILE manifest points to another pair")
            manifest.update(pair_sha256=new_sha, augmentation_parent_pair_sha256=identity["pair"],
                            derived_target_method="support_local_placement_offset")
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        record = dict(case=case, object_id=str(pair["object_ids"][0]), support_id=support,
                      parent_trace_sha256=trace_sha, parent_pair_sha256=identity["pair"],
                      source_video_sha256=identity["video"], parent_geometry_sha256=identity["geometry"],
                      pair_sha256=new_sha, shift_support_xy_mm=local.tolist(), shift_world_m=delta.tolist(),
                      first_carry_source_frame=first, start_lowering_source_frame=last,
                      rows=len(frames), transformed_pose_fields=pose_keys if np.any(local) else [],
                      build_seconds=perf_counter() - start, requires_new_physical_replay=True)
        (package / "augmentation.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        if out.exists():
            raise FileExistsError(out)
        package.rename(out)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path, help="new package directory")
    p.add_argument("--shift-mm", nargs=2, type=float, metavar=("X", "Y"), required=True)
    args = p.parse_args()
    print(json.dumps(build(args.case, args.evidence, args.shift_mm, args.out), indent=2))
