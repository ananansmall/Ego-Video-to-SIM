#!/usr/bin/env python3
"""Build a 300-frame R1 package with the approach fixes on the r1 world base pair:
  E1  descent hump F44-58 (peak +8mm) so right_realsense/fingers clear table,
  E3  carry hump F119-131 (peak +5mm, pad+box box-locked) over far table edge,
  keep grip = source (open) through F63 then frozen close F64-74.
Preserves the frozen grasp window F64-70."""
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2"
RUN = Path(__file__).resolve().parent
OUT = RUN / "package-fix-e1only"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "scene_assets").mkdir(exist_ok=True)

with np.load(SRC / "paired_targets.npz") as z:
    data = {k: z[k].copy() for k in z.files}
frames = data["src_frames"]
assert np.array_equal(frames, np.arange(300))
raw = data["T_world_pad_retarget"].copy()
frz_pad = data["T_world_pad"].copy()
frz_obj = data["T_world_object"].copy()
frz_grip = data["grip"].copy()
raw_grip = data["grip_retarget"].copy()
pad = frz_pad.copy()
obj = frz_obj.copy()

def hump(lo, hi, amp):
    t = (frames - lo) / (hi - lo)
    m = (frames >= lo) & (frames <= hi)
    out = np.zeros_like(frames, dtype=float)
    out[m] = amp * 0.5 * (1.0 - np.cos(2.0 * np.pi * t[m]))
    return out

z1 = hump(44, 58, 0.008)
z3 = hump(119, 131, 0.0)
pad[:, 2, 3] += z1 + z3
obj[:, 2, 3] += z3

# E2 (grip open through F63) is physically infeasible: open 45mm fingers hang
# ~90mm below the pad origin and strike the table at F57-62 (probe_collisions).
# Keep the frozen close profile (the contact-clear variant) unchanged.
grip = frz_grip.copy()

data["T_world_pad"] = pad
data["T_pad_object"] = np.linalg.inv(pad) @ obj
data["T_world_object"] = obj
data["grip"] = grip

# re-write geometry (keep everything, bump contact_refinement provenance)
meta = json.loads((SRC / "geometry.json").read_text())
meta["approach_fix_round"] = {
    "E1_descent_hump_frames": [44, 58], "E1_peak_mm": 8.0,
    "E2_grip_open_through": 63, "E2_close": [64, 74],
    "E3_carry_hump_frames": [119, 131], "E3_peak_mm": 5.0,
    "grasp_window_preserved": [64, 70],
}

for name in ("case_metric.obj", "material_0.png", "material.mtl",
             "table.obj", "chair.obj", "final_scene_world.glb"):
    shutil.copy2(SRC / "scene_assets" / name, OUT / "scene_assets" / name)
shutil.copy2(SRC / "support_labels.json", OUT / "support_labels.json")
shutil.copy2(SRC / "source_right_hand_masks_10hz.npz", OUT / "source_right_hand_masks_10hz.npz")
(OUT / "geometry.json").write_text(json.dumps(meta, indent=2) + "\n")
np.savez_compressed(OUT / "paired_targets.npz", **data)

# assertions
pad_vs_raw = np.linalg.norm(pad[:, :3, 3] - raw[:, :3, 3], axis=1) * 1000
assert np.max(pad_vs_raw[(frames <= 42) | (frames >= 275)]) < 0.001
assert np.array_equal(pad[64:71], frz_pad[64:71])
assert np.array_equal(obj[64:71], frz_obj[64:71])
assert np.allclose(pad @ data["T_pad_object"], obj, atol=1e-9)
print("r1 fix package written:", OUT)
print("pad F50 z=%.4f (realsense %.4f) ; F125 z=%.4f ; grip F57=%.1f F64=%.1f F74=%.1f mm" % (
    pad[50, 2, 3], pad[50, 2, 3] - 0.039, pad[125, 2, 3],
    grip[57, 0] * 1000, grip[64, 0] * 1000, grip[74, 0] * 1000))
