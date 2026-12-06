"""Run the same frozen tabletop 7 physics episode twice with different duck friction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/tabletop/7"
INPUT = ROOT / "inputs/tabletop/7/frozen"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    parent = ROOT / "outputs/experiments"
    parent.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="tabletop7-friction.", dir=parent))
    print(f"Batch: {batch}", flush=True)
    subprocess.run(["sha256sum", "-c", "examples/tabletop/7/FROZEN_INPUTS.sha256"],
                   cwd=ROOT, check=True)
    env = os.environ.copy()
    paths = [str(ROOT / "pipeline/shared"), str(ROOT / "scripts/compat")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    plan = INPUT / "ik_plan.npz"
    scale_range = [0.75, 0.95]
    scale = random.Random(args.seed).uniform(*scale_range)
    manifest = {
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "seed": args.seed, "sample": "tabletop-7", "exploratory_scale_range": scale_range,
        "object_friction_scale": {"baseline": 1., "perturbed": scale},
        "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
    }
    (batch / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    metrics = {}
    for label, factor in manifest["object_friction_scale"].items():
        out = batch / "tabletop-7" / str(args.seed) / label
        out.mkdir(parents=True)
        cmd = [sys.executable, str(EXAMPLE / "replay_frozen.py"), str(INPUT / "package"),
               str(out), "--plan", str(plan)]
        if label == "perturbed":
            cmd.extend(["--object-friction-scale", str(factor)])
        with (out / "replay.log").open("w") as log:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        v = json.loads((out / "verdict.json").read_text())
        trace = out / "exec_trace.npz"
        if hashlib.sha256(trace.read_bytes()).hexdigest() != v["trace_sha256"]:
            raise ValueError(f"{label}: trace hash mismatch")
        if v["object_friction_scale"] != factor or not v["object_shape_friction_static_dynamic"]:
            raise ValueError(f"{label}: missing object material readback or incorrect scale")
        np.testing.assert_allclose(v["object_shape_friction_static_dynamic"],
                                   [[factor, 0.9 * factor]] * len(v["object_shape_friction_static_dynamic"]),
                                   rtol=1e-6)
        with np.load(trace) as data:
            np.testing.assert_array_equal(data["source_frames"], np.arange(113))
            if int(data["physics_substeps"].sum()) != 941 or data["actual_object"].shape != (113, 4, 4):
                raise ValueError(f"{label}: incomplete tabletop 7 physics trace")
            if not np.isfinite(data["actual_object"]).all():
                raise ValueError(f"{label}: nonfinite object poses")
        metrics[label] = {k: v[k] for k in (
            "package_sha256", "object_shape_friction_static_dynamic", "first_lift_with_bilateral_source_frame",
            "measured_open_source_frame", "continuous_chair_only_after_release_s",
            "final_15_frame_drift_mm", "robot_furniture_contact_frames", "training_data_pass")}
    if metrics["baseline"]["package_sha256"] != metrics["perturbed"]["package_sha256"]:
        raise ValueError("A/B used different packages")
    result = json.dumps(metrics, indent=2)
    (batch / "comparison.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
