#!/usr/bin/env python3
import json,re
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
base=Path(__file__).parent
repo=base.parents[4] # examples/egoexplore/ep16/paired-followup/dense_map -> repo root
oldpath=repo/'examples/egoexplore/ep16/full_video/ras/ras_map/ras_raw.npz'
newpath=base/'ras_dense_raw.npz'
with np.load(oldpath) as d: old={k:d[k] for k in d.files}
with np.load(newpath) as d: new={k:d[k] for k in d.files}
plan=json.loads((base/'plan.json').read_text())
train=np.asarray(plan['preserved_anchor_frames'],dtype=int)
idxo={int(f):i for i,f in enumerate(old['source_frames'])}; idxn={int(f):i for i,f in enumerate(new['source_frames'])}
assert set(train)<=idxo.keys() and set(train)<=idxn.keys()
def center(w):
 r=w[:3,:3]; t=w[:3,3]
 return -r.T@t
xo=np.stack([center(old['w2c'][idxo[f]]) for f in train])
xn=np.stack([center(new['w2c'][idxn[f]]) for f in train])
# Umeyama similarity: new camera centers -> old camera centers.
mx=xn.mean(0); my=xo.mean(0); U,S,Vt=np.linalg.svd((xo-my).T@(xn-mx)/len(xn))
D=np.eye(3); D[-1,-1]=np.linalg.det(U@Vt)
R=U@D@Vt
var=np.mean(np.sum((xn-mx)**2,axis=1)); scale=float(np.trace(np.diag(S)@D)/var)
t=my-scale*R@mx
def aligned_centers(fs,src,ix):
 return np.stack([scale*R@center(src['w2c'][ix[f]])+t for f in fs])
# Use the 20 legacy map anchors verbatim and add each exact metric-depth frame
# in the newly inferred world, transformed into the legacy RAS coordinate frame.
add=np.asarray(plan['ef3r_depth_exact_frames'],dtype=int)
old_frames=np.asarray(plan['preserved_anchor_frames'],dtype=int)
new_rows=[idxn[int(f)] for f in add]
new_points=np.einsum('ij,nhwj->nhwi',scale*R,new['points'][new_rows])+t
new_depth=new['depth'][new_rows]*scale
new_w2c=[]
for f in add:
 w=new['w2c'][idxn[int(f)]].copy()
 new_w2c.append(np.block([[w[:3,:3]@R.T, (scale*w[:3,3]-w[:3,:3]@R.T@t)[:,None]],[np.zeros((1,3)),np.ones((1,1))]]))
new_w2c=np.asarray(new_w2c)
# Retained rows are exact original arrays; add rows are metric-depth matched source frames.
keep=[idxo[int(f)] for f in old_frames]
merged_frames=np.r_[old_frames,add]
order=np.argsort(merged_frames); merged_frames=merged_frames[order]
def merge_rows(key,addrows):
 rows=list(old[key][keep])+list(addrows)
 return np.stack(rows)[order]
merged={'source_frames':merged_frames,'w2c':merge_rows('w2c',new_w2c),
 'points':merge_rows('points',new_points),'rgb':merge_rows('rgb',new['rgb'][new_rows]),
 'confidence':merge_rows('confidence',new['confidence'][new_rows]),
 'depth':merge_rows('depth',new_depth),'K_mean':old['K_mean']}
np.savez_compressed(base/'ras_dense_merged.npz',**merged)
# Exact same-source-frame object-depth scale check with ID 0 masks.
ef=torch.load(repo/'examples/egoexplore/ep16/full_video/ef3r/inference_output.pt',map_location='cpu',weights_only=False)
gf=ef['global_frame_indices'].numpy(); dep=ef['depth_metric_global'].numpy(); valid=ef['depth_metric_valid_global'].numpy(); conf=ef['depth_confidence_global'].numpy()
maskdir=repo/'examples/egoexplore/ep16/paired-followup/identity_sam3_depthlinked'
rows=[]
for f in add:
 mp=maskdir/f'F{int(f):06d}_id0000.png'
 if not mp.exists(): continue
 j=np.where(gf==f)[0]
 if not len(j) or not valid[j[0]]: continue
 m=np.asarray(Image.open(mp).convert('L'))>0
 # Resize the same-frame SAM3 object mask and EF3R depth to the RAS pixel grid.
 m=cv2.resize(m.astype(np.uint8),(720,368),interpolation=cv2.INTER_NEAREST)>0
 ed=cv2.resize(dep[j[0]],(720,368),interpolation=cv2.INTER_NEAREST)
 ec=cv2.resize(conf[j[0]],(720,368),interpolation=cv2.INTER_NEAREST)
 rd=new['depth'][idxn[int(f)]]*scale
 ok=m & np.isfinite(ed)&np.isfinite(rd)&(ed>0)&(rd>0)&(ec>0)
 if ok.sum()<30: continue
 ratio=ed[ok]/rd[ok]
 rows.append({'source_frame':int(f),'mask_pixels':int(ok.sum()),'ratio_p50_m_per_ras_unit':float(np.median(ratio)),
  'ratio_p10':float(np.quantile(ratio,.1)),'ratio_p90':float(np.quantile(ratio,.9)),
  'ef3r_depth_p50_m':float(np.median(ed[ok])),'ras_depth_p50_unit':float(np.median(rd[ok]))})
windows=[]
for name,lo,hi in [('carry_to_workbench',2004,2224),('vessel_regrasp',4250,4430)]:
 vals=[r['ratio_p50_m_per_ras_unit'] for r in rows if lo<=r['source_frame']<=hi]
 windows.append({'name':name,'n_frames':len(vals),'scale_p50':float(np.median(vals)) if vals else None,
  'scale_p10_p90':[float(np.quantile(vals,.1)),float(np.quantile(vals,.9))] if vals else None})
# Compare old-map/new-map camera centers on training and withheld original anchors.
old_test=[int(f) for f in old['source_frames'] if int(f) not in set(train)]
camera_holdout=[]
for f in old_test:
 # New RAS did not infer these frames; report old-map train residual only via fit source frames.
 camera_holdout.append(int(f))
loc_new=json.loads((base/'dense_camera_localization.json').read_text())
loc_old=json.loads((repo/'examples/egoexplore/ep16/full_video/paired-followup/dense_camera_localization.json').read_text())
summary={'source_video':'file-015.mp4','exact_vggt_frames':len(new['source_frames']),
 'original_anchor_rows_preserved_verbatim':len(old_frames),'new_metric_depth_rows_added':len(add),
 'training_anchor_frames':train.tolist(),'similarity_new_to_original_map':{'scale':scale,'rotation':R.tolist(),'translation':t.tolist(),
 'train_camera_center_rmse_map_units':float(np.sqrt(np.mean(np.sum((aligned_centers(train,new,idxn)-xo)**2,axis=1))))},
 'original_map_anchors_not_used_for_fit':camera_holdout,
 'object_depth_scaling':{'metric_source':'EF3R depth_metric_global','mask_source':'SAM3 ID0 exact source-frame masks','rows':rows,'window_summary':windows},
 'localization_comparison':{'baseline':loc_old['windows'],'dense':loc_new['windows']},
 'interpretation':'Camera map similarity was fit only using the 20 preserved non-held-out original anchor frames. EF3R object-depth scale ratios are diagnostics and are not a calibration pass.'}
(base/'dense_map_diagnostics.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:summary[k] for k in ['exact_vggt_frames','original_anchor_rows_preserved_verbatim','new_metric_depth_rows_added','similarity_new_to_original_map','object_depth_scaling','localization_comparison']},indent=2))
