import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np

def package_sha256(package):
    digest=hashlib.sha256()
    for name in ('paired_targets.npz','geometry.json','case_metric.obj','material.mtl','material_0.png'):
        digest.update(name.encode())
        digest.update(hashlib.sha256((package/name).read_bytes()).digest())
    return digest.hexdigest()

p=argparse.ArgumentParser()
p.add_argument('original',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--settle-frames',type=int,default=30)
a=p.parse_args()
pkg=a.output/'refined'
shutil.copytree(a.original/'refined',pkg)
gpath=pkg/'geometry.json'
meta=json.loads(gpath.read_text())
meta['settle_only_frames']=a.settle_frames
gpath.write_text(json.dumps(meta,indent=2)+'\n')
with np.load(pkg/'paired_targets.npz') as f:
    targets={k:f[k] for k in f.files}
n=len(targets['src_frames'])
for key,v in list(targets.items()):
    if v.ndim and len(v)==n:
        targets[key]=np.concatenate([v,np.repeat(v[-1:],a.settle_frames,axis=0)])
targets['src_frames']=np.arange(n+a.settle_frames)
np.savez_compressed(pkg/'paired_targets.npz',**targets)
with np.load(a.original/'refined_ik/ik_plan.npz') as f:
    plan={k:f[k] for k in f.files}
for key,v in list(plan.items()):
    if v.ndim and len(v)==n:
        plan[key]=np.concatenate([v,np.repeat(v[-1:],a.settle_frames,axis=0)])
plan['source_frames']=targets['src_frames']
plan['package_sha256']=np.asarray(package_sha256(pkg))
(a.output/'refined_ik').mkdir()
np.savez_compressed(a.output/'refined_ik/ik_plan.npz',**plan)
print(json.dumps({'source_frames':n,'settle_frames':a.settle_frames,
                  'extended_frames':len(targets['src_frames']),
                  'package_sha256':str(plan['package_sha256'])},indent=2))
