#!/usr/bin/env python3
"""Splice the round-1 E1 descent-raise plan (F44-58 wrist lift) onto the frozen
grasp/carry/seating plan with a smooth joint-space crossfade, so that from ~F68
the executed arm/base path is byte-identical to the frozen plan (which is the
only native-gate-passing path).  Physics runs against the FROZEN package with
this mixed plan; package_sha256 is set to the frozen package.

E1 raise: wrist higher during F44-58 (realsense/fingers clear the table).
Crossfade F56-68 in joint space from the E1-resolved plan to the frozen plan.
The two plans track byte-identical pair targets from F58, so the crossfade is
between near-equal poses and the frozen equilibrium is recovered exactly by
the grasp/carry/seating interval."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
EXAMPLE = ROOT / "examples/456483158-mobile-grasp"
PKG = EXAMPLE / "scene_agile/template-456.f9JUrt/refined"
FROZEN_PLAN = EXAMPLE / "scene_agile/template-456.f9JUrt/refined_ik/ik_plan.npz"
E1_PLAN = EXAMPLE / "runs/fix-approach-20261118/refined_ik/ik_plan.npz"  # E1=8mm round-1 plan
RUN = Path(__file__).resolve().parent
OUT = RUN / "blend_ik"
OUT.mkdir(exist_ok=True)

f = np.load(FROZEN_PLAN)
e = np.load(E1_PLAN)
qf, be = f["arm_joint_targets"], f["base_se2"]
qe, ee = e["arm_joint_targets"], e["base_se2"]
assert qf.shape == qe.shape
n = len(qf)

# crossfade window
w0, w1 = 56, 68
t = np.clip((np.arange(n) - w0) / (w1 - w0), 0., 1.)
w = t * t * (3 - 2 * t)          # smoothstep
w[:w0] = 0
w[w1:] = 1
q = qe * (1 - w[:, None]) + qf * w[:, None]
b = ee * (1 - w[:, None]) + be * w[:, None]

# verify: F68+ byte-identical to frozen
assert np.array_equal(q[w1:], qf[w1:])
assert np.array_equal(b[w1:], be[w1:])
# verify max blend discontinuity in joint space
steps = np.abs(np.diff(q, axis=0)).max()
print("max per-frame joint step in mixed plan: %.3f deg" % np.degrees(steps))
print("max joint step frozen: %.3f deg" % np.degrees(np.abs(np.diff(qf, axis=0)).max()))

# package sha must be the frozen package's (physics checks plan.package_sha256==digest)
import hashlib
def package_sha256(package):
    digest = hashlib.sha256()
    files = ["paired_targets.npz", "geometry.json", "case_metric.obj", "material.mtl", "material_0.png"]
    for name in files:
        digest.update(name.encode())
        digest.update(hashlib.sha256((package / name).read_bytes()).digest())
    return digest.hexdigest()
psha = package_sha256(PKG)
print("frozen package sha:", psha, " frozen plan package_sha:", str(f["package_sha256"]))
assert str(f["package_sha256"]) == psha

np.savez_compressed(OUT / "ik_plan.npz",
    source_frames=f["source_frames"], package_sha256=psha,
    base_se2=b, arm_joint_indices=f["arm_joint_indices"], arm_joint_targets=q,
    position_error_mm=f["position_error_mm"], orientation_error_deg=f["orientation_error_deg"])
print("wrote", OUT / "ik_plan.npz")
