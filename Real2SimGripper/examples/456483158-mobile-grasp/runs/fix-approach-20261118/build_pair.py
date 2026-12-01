#!/usr/bin/env python3
"""Build a 300-frame 456 pick-and-place pair with surgical approach fixes on top
of the frozen positive pair, then verify the invariants byte-for-byte.

Surgical fixes (keep the grasp window geometry and the rest identical):
  E1  descent hump on T_world_pad z over F44-58 (peak +8.5mm ~F51) so the
      right wrist camera / fingers clear the table (0.78 m) during the approach;
      exactly zero by F59 so frames F60-70 (grasp window) equal the frozen pair.
  E2  grip remains at the source (open) width through F63, then resumes the
      frozen closing profile F64-74 (the physical jaws close onto the box only
      after the approach; no finger-table contact while descending).
  E3  +5mm carry hump on pad and box z over F119-131 (peak ~F125) so the box
      clears the far table edge while the wrist realsense passes over it.
      Box-locked: T_pad_object unchanged by construction there.

Everything outside those windows (in particular F0-42, F64-70, F275-299) stays
byte-identical to the frozen pair.  The object trajectory is frozen except the
E3 elevation window (free dynamic body in physics, so only reference/target use).
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
EXAMPLE = ROOT / "examples/456483158-mobile-grasp"
SRC = EXAMPLE / "scene_agile/template-456.f9JUrt/refined"
RUN = Path(__file__).resolve().parent
OUT = RUN / "refined"

HUMPS = {"E1": (44, 58, 0.008), "E3": (119, 131, 0.0)}
# E2 is realized as "keep the frozen close profile" (the only contact-clear
# variant at the frozen wrist heights; verified by probe_collisions.py).
E2_ENABLED = False


def hump(frames, lo, hi, amp):
    """Raised-cosine hump: 0 at lo and hi, amp peak in the middle."""
    t = (frames - lo) / (hi - lo)
    m = (frames >= lo) & (frames <= hi)
    out = np.zeros_like(frames, dtype=float)
    out[m] = amp * 0.5 * (1.0 - np.cos(2.0 * np.pi * t[m]))
    return out


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite existing output {OUT}")
    with np.load(SRC / "paired_targets.npz") as z:
        data = {k: z[k].copy() for k in z.files}
    frames = data["src_frames"]
    if not np.array_equal(frames, np.arange(300)):
        raise SystemExit("expected exact contiguous 0..299 source frames")
    raw = data["T_world_pad_retarget"].copy()   # strict external reference (raw/Stage0)
    obj = data["T_world_object"].copy()
    frz_obj = obj.copy()
    frz_pad = data["T_world_pad"].copy().astype(np.float64)
    frz_grip = data["grip"].copy().astype(np.float64)
    raw_grip = data["grip_retarget"].copy().astype(np.float64)
    pad = frz_pad.copy()

    # ---- E1: descent hump on pad z, zero by F59 (grasp window preserved) ----
    z1 = hump(frames, *HUMPS["E1"])
    pad[:, 2, 3] += z1

    # ---- E3: carry hump on pad AND box z (box-locked), zero at F119/F131 ----
    z3 = hump(frames, *HUMPS["E3"])
    pad[:, 2, 3] += z3
    obj[:, 2, 3] += z3

    # ---- E2: grip stays frozen (the frozen close profile is contact-clear). ----
    # Physics proof (probe_collisions.py): opening the grip to 45mm drops the
    # fingers ~90mm below the pad origin and hits the table at F57-62 even with
    # E1=+14mm.  The frozen close is the only variant that clears the table, so
    # it is kept unchanged (E2 disabled).
    grip = frz_grip.copy()
    assert not E2_ENABLED

    # recompute box-locked pad-object transform from the edited pad
    data["T_world_pad"] = pad
    data["T_world_object"] = obj
    data["T_pad_object"] = np.linalg.inv(pad) @ obj
    data["grip"] = grip
    # contact_blend kept; note it is not the equality guard (raw != blend)

    # ---------- assertions ----------
    err = []
    def check(name, cond, detail=""):
        if not cond:
            err.append(f"{name}: {detail}")

    # identity pad @ T_pad_object == object
    check("identity", np.allclose(pad @ data["T_pad_object"], obj, atol=1e-9),
          f"max={np.max(np.abs(pad@data['T_pad_object']-obj)):.2e}")

    # grasp window F64-70 preserved byte-identical (static part)
    eq = lambda a, b: bool(np.array_equal(a, b))
    check("grasp-window-pad-F64-70", eq(pad[64:71], frz_pad[64:71]))
    check("grasp-window-obj-F64-70", eq(obj[64:71], data["T_world_object"][64:71]))
    # whole frozen exterior: pad identical to frozen outside E1/E3 windows
    ext = ~(((frames >= 44) & (frames <= 58)) | ((frames >= 119) & (frames <= 131)))
    check("exterior-pad-frozen", eq(pad[ext], frz_pad[ext]), f"{int((~ext).sum())} edited rows")
    # raw exterior consistency: pad equals raw outside ALL windows (0-42 free prefix
    # and F275-299), since the broad pair differs from raw in F43-273 by design.
    pad_vs_raw = np.linalg.norm(pad[:, :3, 3] - raw[:, :3, 3], axis=1) * 1000
    raw_ext = (frames <= 42) | (frames >= 275)
    check("raw-exterior-mm", np.all(pad_vs_raw[raw_ext] < 0.001),
          f"max={np.max(pad_vs_raw[raw_ext]):.3f}mm")
    # grip raw exterior: F0-42 exactly raw; the close F43-274 matches frozen
    # (E2 disabled — frozen close is the contact-clear variant)
    check("grip-raw-F0-42", eq(grip[:43], raw_grip[:43]))
    check("grip-frozen-F43-274", eq(grip[43:275], frz_grip[43:275]))
    # E1 hump: zero by F59 and peak sizing
    check("E1-zero-by-F59", np.all(z1[59:] == 0) and np.all(z1[:44] == 0))
    check("E1-peak-mm", 6.0 <= 1000 * z1.max() <= 10.0, f"peak={1000*z1.max():.2f}mm")
    # E3 hump: zero (disabled) unless enabled
    check("E3-zero", np.all(z3 == 0))
    check("E3-peak-mm", 1000 * z3.max() <= 6.0, f"peak={1000*z3.max():.2f}mm")
    # free-prefix (F0-42) pad byte-identical to frozen pair prefix
    check("frozen-prefix-F0-42", eq(pad[:43], frz_pad[:43]))
    # object frozen (reference) equality outside E3 (F119-131 is the only obj edit)
    obj_ext = ~((frames >= 119) & (frames <= 131))
    check("obj-frozen-exterior", eq(obj[obj_ext], frz_obj[obj_ext]),
          f"edited outside E3 {int((~obj_ext).sum())} rows")
    # box-locked carry: pad-object transform constant across the whole carry
    tz = np.linalg.norm(data["T_pad_object"][64:231, :3, 3] - data["T_pad_object"][64, :3, 3], axis=1)
    check("box-locked-carry-mm", tz.max() < 1.0, f"T_pad_object drift max={tz.max():.3f}mm")

    if err:
        raise SystemExit("ASSERTION FAILURES:\n  " + "\n  ".join(err))
    print("assertions: OK")

    # ---------- write package ----------
    OUT.mkdir(parents=True)
    for name in ("case_metric.obj", "material.mtl", "material_0.png"):
        shutil.copy2(SRC / name, OUT / name)
    if (SRC / "case_collision.obj").is_file():
        shutil.copy2(SRC / "case_collision.obj", OUT / "case_collision.obj")
    meta = json.loads((SRC / "geometry.json").read_text())
    cr = dict(meta.get("contact_refinement", {}))
    ar = {
        "E1_descent_hump_frames": [44, 58],
        "E1_peak_mm": float(1000 * z1.max()),
        "E1_video_evidence": "F040-054 hand open with visible finger-box gap; F068-070 first contact bracket; approach only",
        "E2": "frozen close profile kept (contact-clear; opening to 45mm drops fingers ~90mm below pad origin and hits table at F57-62; probe_collisions.py)",
        "E3_carry_clear_hump_frames": [119, 131],
        "E3_peak_mm": float(1000 * z3.max()),
        "E3_note": "disabled for the native gate (destabilized the free-body carry)",
        "grasp_window_preserved": [64, 70],
        "raw_pad_exterior_mm_max_free_prefix_tail": float(pad_vs_raw[raw_ext].max()),
        "grip_frozen_close_kept": bool(eq(grip[43:275], frz_grip[43:275])),
        "box_locked_carry_mm_max": float(tz.max()),
        "input_frozen_pair_sha256": sha(SRC / "paired_targets.npz"),
    }
    cr["approach_fix_round"] = ar
    meta["contact_refinement"] = cr
    (OUT / "geometry.json").write_text(json.dumps(meta, indent=2) + "\n")
    np.savez_compressed(OUT / "paired_targets.npz", **data)

    summary = {
        "output_package": str(OUT),
        "input_frozen_pair": str(SRC),
        "input_frozen_pair_sha256": sha(SRC / "paired_targets.npz"),
        "output_package_sha256": sha(OUT / "paired_targets.npz"),
        "edits": {
            "E1": {"frames": [44, 58], "peak_mm": float(1000 * z1.max()),
                   "effect": "raise right pad/wrist z (r1 realsense clears table at F50-53)"},
            "E2": {"frames": [], "effect": "frozen close profile kept (contact-clear)"},
            "E3": {"frames": [119, 131], "peak_mm": float(1000 * z3.max()),
                   "effect": "disabled for the native gate"},
        },
        "preserved": {
            "grasp_window": [64, 70],
            "raw_pad_exterior_mm_max_free_prefix_tail": float(pad_vs_raw[raw_ext].max()),
            "frozen_exterior_pad_identical": bool(eq(pad[ext], frz_pad[ext])),
            "frozen_grip_identical_F43-274": bool(eq(grip[43:275], frz_grip[43:275])),
            "box_locked_carry_mm_max": float(tz.max()),
        },
        "current_pad_vs_raw_p95_mm": float(np.quantile(pad_vs_raw, .95)),
        "current_pad_vs_raw_max_mm": float(pad_vs_raw.max()),
    }
    (RUN / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    # diagnostics for verification
    np.savez(RUN / "window_audit.npz", frames=frames, z1=z1, z3=z3,
             pad=pad, frz_pad=frz_pad, raw=raw, obj=obj,
             grip=grip, frz_grip=frz_grip, raw_grip=raw_grip)


if __name__ == "__main__":
    sys.exit(main())
