import argparse,json,shutil
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'456483158-mobile-grasp/scene_agile'))
from replay_paired_scene import package_sha256

p=argparse.ArgumentParser()
p.add_argument('original',type=Path); p.add_argument('output',type=Path)
p.add_argument('--open-clearance',type=float)
p.add_argument('--settle-frames',type=int,default=0)
a=p.parse_args()
pkg=a.output/'refined'
shutil.copytree(a.original/'refined',pkg)
gpath=pkg/'geometry.json'
meta=json.loads(gpath.read_text())
if a.open_clearance is not None:
    meta['mobile_release']['open_clearance_m']=a.open_clearance
if a.settle_frames:
    meta['settle_only_frames']=a.settle_frames
gpath.write_text(json.dumps(meta,indent=2)+'\n')
with np.load(pkg/'paired_targets.npz') as f:
    targets=dict(f)
frames=targets['src_frames']
n=len(frames)
def append(data):
    for key,v in data.items():
        if v.ndim and len(v)==n:
            data[key]=np.repeat(v[-1:],a.settle_frames,axis=0)
            data[key]=np.concatenate([v,data[key]])
if a.settle_frames:
    append(targets)
    targets['src_frames']=np.arange(n+a.settle_frames)
    np.savez_compressed(pkg/'paired_targets.npz',**targets)
with np.load(a.original/'refined_ik/ik_plan.npz') as f:
    plan=dict(f)
if a.settle_frames:
    append(plan); plan['source_frames']=targets['src_frames']
plan['package_sha256']=package_sha256(pkg)
(a.output/'refined_ik').mkdir()
np.savez_compressed(a.output/'refined_ik/ik_plan.npz',**plan)
