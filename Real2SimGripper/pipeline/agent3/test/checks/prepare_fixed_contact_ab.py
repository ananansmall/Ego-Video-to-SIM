#!/usr/bin/env python3
"""Build HOI4D fixed-base A/B packages in a fresh temporary directory."""
import hashlib
import json
import pathlib
import shutil
import sys
import numpy as np

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if len(sys.argv) != 3:
    raise SystemExit("usage: prepare_fixed_contact_ab.py FROZEN_PACKAGE NEW_DIRECTORY")
source = pathlib.Path(sys.argv[1]).resolve()
root = pathlib.Path(sys.argv[2]).resolve()
if root.exists():
    raise SystemExit(f"destination already exists: {root}")
a_pkg, b_pkg = root / "A/package", root / "B/package"
shutil.copytree(source, b_pkg)
shutil.copytree(source, a_pkg)
pair = source / "paired_targets.npz"
with np.load(pair, allow_pickle=False) as z:
    arrays = {k: np.array(z[k], copy=True) for k in z.files}
manifest = json.loads((source / "agile_pair_manifest.json").read_text())
frames = arrays["src_frames"]
mask = np.zeros(len(frames), dtype=bool)
windows = []
for item in manifest["windows"]:
    first, last = map(int, item["source_frames"])
    mask |= (frames >= first) & (frames <= last)
    windows.append({k: item[k] for k in ("window_id", "source_frames", "changed_source_frames", "contact_evidence_frames")})
new_pad, new_grip, new_rel = (arrays[k] for k in ("T_world_pad", "grip", "T_pad_object"))
new_pad[mask] = arrays["T_world_pad_retarget"][mask]
new_grip[mask] = arrays["grip_retarget"][mask]
for i in np.flatnonzero(mask):
    new_rel[i] = np.linalg.inv(new_pad[i]) @ arrays["T_world_object"][i]
np.savez_compressed(a_pkg / "paired_targets.npz", **arrays)
a_manifest = manifest.copy()
a_manifest["pair_sha256"] = sha(a_pkg / "paired_targets.npz")
(a_pkg / "agile_pair_manifest.json").write_text(json.dumps(a_manifest, indent=2) + "\n")
print(json.dumps({"root": str(root), "windows": windows, "B_pair_sha256": sha(b_pkg / "paired_targets.npz"),
                  "A_pair_sha256": sha(a_pkg / "paired_targets.npz"), "window_rows": int(mask.sum())}, indent=2))
