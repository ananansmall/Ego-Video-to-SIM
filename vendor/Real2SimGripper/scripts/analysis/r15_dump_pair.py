# -*- coding: utf-8 -*-
"""Dump Chairbottle round6 stage1-r2 pair arrays and scene support info for R15 scene review."""
import json
from pathlib import Path
import numpy as np

PAIR = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review/round6/chairbottle/stage1-r2/pair")

d = np.load(PAIR / "paired_targets.npz", allow_pickle=False)
print("KEYS:", list(d.files))
for k in d.files:
    a = d[k]
    print("  ", k, a.shape, a.dtype)

frames = d["src_frames"].astype(int)
objid = d["object_ids"].astype(str)
supid = d["support_ids"].astype(str)
Tobj = d["T_world_object"]
Tpad = d["T_world_pad"]
grip = d["grip"]
gstate = d["grip_states"]

print("n frames", len(frames), "fps", d["video_fps"])
print("object_ids unique:", sorted(set(objid)))
print("support_ids unique:", sorted(set(supid)))
uniq_sup = [(i, s) for i, s in enumerate(supid)]
# transitions of support_ids
prev = None
for i, s in enumerate(supid):
    if s != prev:
        print("support transition at row", i, "frame", frames[i], "->", repr(s))
        prev = s

# object pose bounds
print("Tobj p min/max xyz:")
for a in range(3):
    print("  ", "xyz"[a], float(Tobj[:, a, 3].min()), float(Tobj[:, a, 3].max()))
print("Tpad p z min/max:", float(Tpad[:, 2, 3].min()), float(Tpad[:, 2, 3].max()))

# initial object pose and orientation (quat), object mesh z extent from geometry
meta = json.loads((PAIR / "geometry.json").read_text())
obj = meta["objects"][objid[0]]
print("object mesh:", obj)
print("supports:", json.dumps(meta["supports"], indent=1))

def show_frame(ridx):
    i = int(np.searchsorted(frames, ridx))
    if i >= len(frames):
        return
    p = Tobj[i, :3, 3]
    R = Tobj[i, :3, :3]
    # decompose rotation to euler
    from scipy.spatial.transform import Rotation
    e = Rotation.from_matrix(R).as_euler("xyz", degrees=True)
    print(f"  frame {ridx}: i={i} sup={supid[i]!r} obj_p=({p[0]:+.4f},{p[1]:+.4f},{p[2]:+.4f}) euler_deg={e.round(3)} grip={grip[i].round(4)} state={gstate[i]}")

print("== key source frames ==")
for f in [0, 24, 36, 42, 156, 168, 198, 222, 228, 567, 570, 576, 588, 591 - 1]:
    show_frame(f)

# support centers
for name, s in meta["supports"].items():
    print(f"support {name}: center={s['center']} half={s['half_extents']} mesh={s['collision_mesh']}")

# mass
print("mass_kg:", obj["mass_kg"])
print("posture_release events:")
for ev in meta.get("multi_release_events", []):
    print("  ", ev.get("event_id"), ev.get("request_frame"), ev.get("source_window"), "support", ev.get("support_actor_id"))
