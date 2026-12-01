import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
root=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle')
base=root/'ras-r1.rdYfGP'; out=root/'t3-registration-residuals-luna'
out.mkdir(exist_ok=True)
manifest=json.loads((base/'ras/source_manifest.json').read_text())
ids=np.asarray(manifest['extrinsic_source_frames'])
raw=np.load(base/'ras_map/ras_raw.npz'); assert np.array_equal(ids,raw['source_frames'])
A=np.asarray(json.loads((base/'ras/coordinate_alignment.json').read_text())['R'])
ext=np.array([np.loadtxt(base/f'ras/extrinsics/{i}.txt') for i in range(len(ids))])
# source raw is w2c; saved output extrinsics match W2C_raw @ A.T. Thus output c2w is A @ C2W_raw.
Rras=np.einsum('ij,njk->nik',A,np.transpose(raw['w2c'][:,:3,:3],(0,2,1)))
Cras=-(Rras @ np.einsum('nij,nj->ni',raw['w2c'][:,:3,:3],raw['w2c'][:,:3,3])[:,:,None]) if False else np.array([-(m[:3,:3].T@m[:3,3]) for m in ext])
E=np.load('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/chairbottle/camera/traj_c2w.npy')
# Saved ext is explicit W2C in registered frame. Consistency assertions establish pairing + expected rotation.
assert np.max(np.abs(ext[:,:3,:3]-raw['w2c'][:,:3,:3]@A.T)) < 1e-5
Cef=E[ids,:3,3]; Ref=E[ids,:3,:3]
def sim(X,Y):
 x=X.mean(0); y=Y.mean(0); U,S,Vt=np.linalg.svd((X-x).T@(Y-y)); D=np.diag([1,1,np.linalg.det(Vt.T@U.T)]); R=Vt.T@D@U.T; s=np.sum(S*np.diag(D))/np.sum((X-x)**2); b=y-s*R@x; return s,R,b
# Original designated early fit ids; validate all IDs are within sampled map.
train_ids=np.array([i for i in [0,20,40,60,80,100,120,140,160,180,200,220,240,260,280,300,320,340,360,380,400,420,440,460,480,500] if i in set(ids)])
tr=np.isin(ids,train_ids); s,R,b=sim(Cras[tr],Cef[tr]); pred=s*(R@Cras.T).T+b
pos=np.linalg.norm(pred-Cef,axis=1)*1000
rot=np.degrees(Rotation.from_matrix(np.einsum('ij,njk->nik',R,Rras).transpose(0,2,1)@Ref).magnitude())
# explicit named subsets
late=np.isin(ids,[560,580,588,591]); early_hold=(ids<560)&~tr
mid=(ids>=520)&(ids<560)&~tr
rows=[]
for i,p,r in zip(ids,pos,rot): rows.append({'frame':int(i),'translation_mm':round(float(p),2),'rotation_deg':round(float(r),3),'subset':'train' if i in train_ids else 'white_chair_final' if i in [560,580,588,591] else 'later_pre_final' if i>=520 else 'early_holdout'})
def stats(mask):
 v=np.array([(pos[k],rot[k]) for k in range(len(ids)) if mask[k]])
 return {'n':len(v),'pos_p50_mm':round(float(np.quantile(v[:,0],.5)),2),'pos_p95_mm':round(float(np.quantile(v[:,0],.95)),2),'rot_p50_deg':round(float(np.quantile(v[:,1],.5)),3),'rot_p95_deg':round(float(np.quantile(v[:,1],.95)),3)} if len(v) else {'n':0}
res={'convention':'saved extrinsics verified as world-to-camera; c2w rotation = inverse(saved W2C); A @ raw_c2w matches; proper-rotation Umeyama on centers only','train_ids':train_ids.tolist(),'scale':float(s),'all_fit':stats(np.ones(len(ids),bool)),'early_holdout':stats(early_hold),'later_pre_final':stats(mid),'white_chair_final':stats(late),'all_later':stats((ids>=520)&~tr),'per_frame':rows}
(out/'residuals.json').write_text(json.dumps(res,indent=2))
print(json.dumps(res,indent=2))
