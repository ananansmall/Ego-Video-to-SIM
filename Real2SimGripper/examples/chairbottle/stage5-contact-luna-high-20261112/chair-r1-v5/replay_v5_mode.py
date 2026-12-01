#!/usr/bin/env python3
"""Run one stage of the generic paired-scene replay with planar base only in PhysX."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
sys.path.insert(0, str(ROOT / "examples/456483158-mobile-grasp/scene_agile"))
import replay_paired_scene as rp


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_full_scene(package):
    meta = json.loads((package / "geometry.json").read_text())
    full = meta.get("full_scene")
    if full is None:
        raise ValueError("package has no registered full-scene manifest")
    asset = Path(meta["mobile_release"]["scene_asset"])
    for name, expected in full["files"].items():
        path = asset / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"full-scene asset hash mismatch: {path}")
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("plan", "physics", "render"))
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    package, output = args.package.resolve(), args.output.resolve()
    meta = check_full_scene(package)
    original_build = rp.build_scene

    def build_scene(supports, planar_base=False, scene_meshes=None):
        use_planar = args.mode == "physics"
        return original_build(supports, planar_base=use_planar, scene_meshes=scene_meshes)

    rp.build_scene = build_scene
    common = dict(package=package, output=output, base_lead=.35,
                  source_window=None, base_station=None, plan_only=False,
                  plan=None, render_trace=None, render=False)
    if args.mode == "plan":
        common["plan_only"] = True
    elif args.mode == "physics":
        if args.plan is None or not args.plan.is_file():
            raise FileNotFoundError("--plan must name the reviewed IK plan")
        common["plan"] = args.plan.resolve()
    else:
        if args.trace is None or not args.trace.is_file():
            raise FileNotFoundError("--trace must name the completed physics trace")
        common["render_trace"] = args.trace.resolve()
    rp.replay(argparse.Namespace(**common))


if __name__ == "__main__":
    main()
