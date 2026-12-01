#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np, torch
base=Path(__file__).parent
repo=base.parents[4]
ef=torch.load(repo/'examples/egoexplore/ep16/full_video/ef3r/inference_output.pt',map_location='cpu',weights_only=False)
full=ef['camera_pose_metric_full'].numpy()
plan=json.loads((base/'plan.json').read_text())
anchors=plan['preserved_anchor_frames']
hold=plan['heldout_frames_preserved_without_fit']
def c2w_center(w): return -w[:3,:3].T@w[:3,3]
def umeyama(src,dst):
 x=np.asarray(src); y=np.asarray(dst); mx=x.mean(0);my=y.mean(0)
 U,S,Vt=np.linalg.svd((y-my).T@(x-mx)/len(x)); D=np.eye(3);D[-1,-1]=np.linalg.det(U@Vt);R=U@D@Vt
 scale=float(np.trace(np.diag(S)@D)/np.mean(np.sum((x-mx)**2,axis=1)))
 return scale,R,my-scale*R@mx
def ang(A,B):
 c=np.clip((np.trace(A.T@B)-1)/2,-1,1);return float(np.degrees(np.arccos(c)))
def assess(name,mapfile,locfile):
 with np.load(mapfile) as d: m={k:d[k] for k in d.files}
 ix={int(f):i for i,f in enumerate(m['source_frames'])}
 avail=[f for f in anchors if f in ix]
 sc,rot,tr=umeyama([c2w_center(m['w2c'][ix[f]]) for f in avail],
                    [c2w_center(full[f]) for f in avail])
 loc=json.loads(locfile.read_text())
 rows=[r for r in loc['rows'] if r.get('status')=='localized' and r['source_frame'] in hold]
 pe=[];ae=[]; details=[]
 for r in rows:
  f=int(r['source_frame']);W=np.asarray(r['w2c']); predc=sc*rot@c2w_center(W)+tr; target=full[f]
  e=float(np.linalg.norm(predc-c2w_center(target))*1000)
  Rcw=rot@W[:3,:3].T; a=ang(Rcw,target[:3,:3])
  pe.append(e);ae.append(a);details.append({'source_frame':f,'position_error_mm':e,'orientation_error_deg':a})
 return {'name':name,'fit_anchor_count':len(avail),'fit_scale_m_per_map_unit':sc,
  'heldout_count':len(rows),'heldout_frames':hold,'position_p50_p95_mm':[float(np.median(pe)),float(np.quantile(pe,.95))] if pe else None,
  'orientation_p50_p95_deg':[float(np.median(ae)),float(np.quantile(ae,.95))] if ae else None,'rows':details}
result={'validation':'Fit map-to-EF3R Sim3 using only 20 preserved original RAS anchor frames; score exact held-out PnP query frames from existing local_camera_tracker_validation.json windows.',
 'dense':assess('dense',base/'ras_dense_raw.npz',base/'dense_camera_localization.json'),
 'baseline':assess('baseline',repo/'examples/egoexplore/ep16/full_video/ras/ras_map/ras_raw.npz',repo/'examples/egoexplore/ep16/full_video/paired-followup/dense_camera_localization.json')}
(base/'heldout_camera_track.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'dense':{k:v for k,v in result['dense'].items() if k!='rows'},'baseline':{k:v for k,v in result['baseline'].items() if k!='rows'}},indent=2))
