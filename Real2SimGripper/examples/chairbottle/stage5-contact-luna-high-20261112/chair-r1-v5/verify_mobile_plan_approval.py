#!/usr/bin/env python3
"""Bind a reviewed IK approval to the exact package, plan, and metrics hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
sys.path.insert(0, str(ROOT / "examples/456483158-mobile-grasp/scene_agile"))
from replay_paired_scene import package_sha256


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package", type=Path)
    ap.add_argument("plan", type=Path)
    ap.add_argument("metrics", type=Path)
    ap.add_argument("approval", type=Path)
    a = ap.parse_args()
    approval = json.loads(a.approval.read_text())
    expected = {
        "approved": True,
        "package_sha256": package_sha256(a.package),
        "ik_plan_sha256": sha(a.plan),
        "ik_metrics_sha256": sha(a.metrics),
    }
    for key, value in expected.items():
        if approval.get(key) != value:
            raise ValueError(f"reach approval {key} mismatch: expected {value}, got {approval.get(key)}")
    print(json.dumps(expected, indent=2))


if __name__ == "__main__":
    main()
