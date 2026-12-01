"""Exercise the production R1 runner using the recorded bp14 dual retarget targets."""
import json
import sys
from pathlib import Path
import numpy as np

run = Path(__file__).resolve().parent
repo = run.parents[3]
sys.path.insert(0, str(repo/"scripts"))
import robotwin_r1_duck_grasp as rg

package = run/"bp14_production"/"package"
package.mkdir(parents=True, exist_ok=True)
fixture = repo/"examples/r1_multicontact/diagnostic-fixture"
meta = json.loads((fixture/"geometry.json").read_text())
meta["instruction"] = "Motion-only integration check; the fixture is outside the work area."
meta["supports"]["bench"]["center"] = [3., 3., .6]
meta["base_reference_xy_tolerance_m"] = .35
for name in ("case_metric.obj", "case_collision.obj", "material.mtl", "material_0.png"):
    link = package/name
    if not link.is_symlink():
        link.symlink_to(fixture/name)
with np.load(run/"independent-bp14/bp14_dual_targets.npz") as data:
    n = len(data["source_frame"])
    right, left = data["T_world_pad_right"], data["T_world_pad_left"]
    base = data["base_reference_se2"].copy()
    base[:, :2] += np.asarray(rg.R1_BASE_P)[:2]
    obj = np.repeat(np.eye(4)[None], n, axis=0)
    obj[:, :3, 3] = [3., 3., .75]
    meta["ik_initial_arm_seed_rad"] = np.r_[data["right_arm"][0], np.zeros(4), data["left_arm"][0]].tolist()
    np.savez_compressed(package/"paired_targets.npz", src_frames=data["source_frame"], video_fps=10.,
        grip_states=np.zeros(n), grip=data["grip_right"], T_world_pad=right, T_world_pad_left=left,
        left_pad_valid=np.ones(n,dtype=bool), grip_left=data["grip_left"], T_world_object=obj,
        object_ids=np.repeat("flask",n), support_ids=np.repeat("bench",n), base_reference_se2=base)
(package/"geometry.json").write_text(json.dumps(meta, indent=2)+"\n")
