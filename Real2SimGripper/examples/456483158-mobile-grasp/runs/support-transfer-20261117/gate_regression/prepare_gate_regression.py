"""Run frozen physical release with a shifted source index and displaced-support control."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

r=Path("examples/456483158-mobile-grasp")
sys.path.insert(0,str((r/"scene_agile").resolve()))
from replay_paired_scene import package_sha256

baseline=r/"runs/f75-source-ab-20261117/baseline/frozen"
out=r/"runs/support-transfer-20261117/gate_regression"
for mode in ("offset_source","missing_support"):
    root=out/mode
    pkg=root/"package"
    shutil.copytree(baseline/"refined",pkg,dirs_exist_ok=True)
    num=731
    with np.load(pkg/"paired_targets.npz",allow_pickle=False) as a:
        targets={k:a[k].copy() for k in a.files}
    meta=json.loads((pkg/"geometry.json").read_text())
    finish=meta["finish_456"]
    if mode=="offset_source":
        targets["src_frames"]+=num
        for k in ("base_arrival_frame","seat_frame","release_earliest"):
            finish[k]+=num
        finish["tail"]["frames"]=[f+num for f in finish["tail"]["frames"]]
    else:
        asset=root/"scene_assets"
        shutil.copytree(Path(finish["scene_asset"]),asset,dirs_exist_ok=True)
        chair=asset/"chair.obj"
        with chair.open() as f:
            obj=f.readlines()
        with chair.open("w") as f:
            for row in obj:
                if row.startswith("v "):
                    _,x,y,z=row.split()[:4]
                    row=f"v {x} {y} {float(z)-.4:.10f}\n"
                f.write(row)
        finish["scene_asset"]=str(asset.resolve())
        meta["full_scene"]["files"]["chair.obj"]=hashlib.sha256(chair.read_bytes()).hexdigest()
    (pkg/"geometry.json").write_text(json.dumps(meta,indent=2)+"\n")
    np.savez_compressed(pkg/"paired_targets.npz",**targets)
    with np.load(baseline/"refined_ik/ik_plan.npz",allow_pickle=False) as a:
        q={k:a[k].copy() for k in a.files}
    q["package_sha256"]=np.array(package_sha256(pkg))
    q["source_frames"]=targets["src_frames"]
    np.savez_compressed(root/"ik_plan.npz",**q)

