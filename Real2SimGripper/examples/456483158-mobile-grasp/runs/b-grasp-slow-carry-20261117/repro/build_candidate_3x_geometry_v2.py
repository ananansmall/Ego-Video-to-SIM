#!/usr/bin/env python3
import hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper'); EX=ROOT/'examples/456483158-mobile-grasp'; RUN=EX/'runs/b-grasp-slow-carry-20261117'
SRC=RUN/'candidate_2x_geometry_v2_prefixsafe/package'; DST=RUN/'candidate_3x_geometry_v2_prefixsafe/package'; PLAN2=RUN/'candidate_2x_geometry_v2_prefixsafe/ik/ik_plan.npz'; B=EX/'runs/f75-source-ab-20261117/candidates/B_source_local'
DST.mkdir(parents=True,exist_ok=True); shutil.copy2(SRC/'geometry.json',DST/'geometry.json')
for name in ('case_metric.obj','material.mtl','material_0.png'): shutil.copy2(SRC/name,DST/name)
with np.load(SRC/'paired_targets.npz') as z: old={k:z[k].copy() for k in z.files}
old_t=old['source_time_frames'].astype(float); new_t=np.r_[np.arange(82,dtype=float),82.+np.arange(652,dtype=float)/3.]
if len(new_t)!=734 or abs(new_t[-1]-299.)>1e-9 or not np.all(np.diff(new_t)>0): raise SystemExit('Bad source-time grid')
def pose_interp(p,t):
 p=np.asarray(p,float); lo=np.searchsorted(old_t,t,side='right')-1; lo=np.clip(lo,0,len(old_t)-1); hi=np.minimum(lo+1,len(old_t)-1); u=(t-old_t[lo])/(old_t[hi]-old_t[lo]+1e-30); out=np.repeat(np.eye(4)[None],len(t),axis=0)
 for i,(l,h,a) in enumerate(zip(lo,hi,u)):
  out[i,:3,3]=(1-a)*p[l,:3,3]+a*p[h,:3,3]
  if l==h or a<=0: out[i,:3,:3]=p[l,:3,:3]
  elif a>=1: out[i,:3,:3]=p[h,:3,:3]
  else: out[i,:3,:3]=Slerp([0.,1.],Rotation.from_matrix(np.stack((p[l,:3,:3],p[h,:3,:3]))))([a]).as_matrix()[0]
 return out
def sample(a):
 a=np.asarray(a)
 if a.ndim==0 or len(a)!=len(old_t): return a.copy()
 if a.ndim==3 and a.shape[1:]==(4,4): return pose_interp(a,new_t)
 if a.ndim==3 and a.shape[1:]==(3,3):
  lo=np.searchsorted(old_t,new_t,side='right')-1;lo=np.clip(lo,0,len(old_t)-1);hi=np.minimum(lo+1,len(old_t)-1);u=(new_t-old_t[lo])/(old_t[hi]-old_t[lo]+1e-30);out=np.empty((len(new_t),3,3))
  for i,(l,h,x) in enumerate(zip(lo,hi,u)):
   if l==h or x<=0:out[i]=a[l]
   elif x>=1:out[i]=a[h]
   else:out[i]=Slerp([0.,1.],Rotation.from_matrix(np.stack((a[l],a[h]))))([x]).as_matrix()[0]
  return out
 lo=np.searchsorted(old_t,new_t,side='right')-1;lo=np.clip(lo,0,len(old_t)-1);hi=np.minimum(lo+1,len(old_t)-1);u=(new_t-old_t[lo])/(old_t[hi]-old_t[lo]+1e-30)
 if a.dtype.kind in 'biu': return a[lo].copy()
 flat=a.reshape(len(old_t),-1); out=np.empty((len(new_t),flat.shape[1]),dtype=float)
 for j in range(flat.shape[1]): out[:,j]=np.interp(new_t,old_t,flat[:,j])
 return out.reshape((len(new_t),)+a.shape[1:])
data={k:sample(v) for k,v in old.items()}
data['src_frames']=np.arange(len(new_t),dtype=int);data['source_time_frames']=new_t.copy()
# Keep transforms exactly coherent after interpolation.
data['T_pad_object']=np.linalg.inv(data['T_world_pad'])@data['T_world_object']
data['T_gripper_object']=np.linalg.inv(data['T_world_gripper'])@data['T_world_object']
# Prefix rows use the original B source package exactly.
with np.load(B/'refined/paired_targets.npz') as z: bpair={k:z[k].copy() for k in z.files}
for k,v in data.items():
 if k in bpair and v.ndim>0 and bpair[k].ndim>0 and v.shape[0]>=82 and bpair[k].shape[0]>=82 and v.shape[1:]==bpair[k].shape[1:]: v[:82]=bpair[k][:82]
data['src_frames']=np.arange(len(new_t),dtype=int);data['source_time_frames']=new_t.copy()
np.savez_compressed(DST/'paired_targets.npz',**data)
meta=json.loads((DST/'geometry.json').read_text()); finish=meta['finish_456']; events=finish.get('source_event_frames')
if not events: raise SystemExit('Missing preserved original source event definitions')
def row(f): return int(f) if f<=81 else int(round(82.+(f-82.)*3.))
for k,v in events.items(): finish[k]=row(float(v))
tail=finish.get('source_tail_frames',finish['tail']['frames']);finish['tail']['frames']=[row(float(v)) for v in tail];finish['source_tail_frames']=tail
meta['slow_carry_3x']={'prefix_source_frames_exact':[0,81],'source_time_frames_formula':'row<82: source_time=row; row>=82: source_time=82+(row-82)/3','simulation_output_fps':30.0,'physics_dt_s':.004,'expanded_rows':len(new_t),'post_grasp_source_frames_per_sim_sample':1/3,'expected_physics_substeps':int(np.floor(len(new_t)*250/30)),'source_event_frames':events,'row_event_frames':{k:finish[k] for k in events},'source_tail_frames':tail,'row_tail_frames':finish['tail']['frames'],'note':'Time progression only; no base_reference route field; B F0-F81 targets and physics plan are exact. The F180-F222 seat orientation blend is the same 72-degree geometry-v2 as the 2x candidate.'}
(DST/'geometry.json').write_text(json.dumps(meta,indent=2)+'\n')
# Retiming the already tested no-route 2x geometry plan keeps the same path while advancing source time at 1/3 frame per output sample.
with np.load(PLAN2) as z: p2={k:z[k].copy() for k in z.files}
plan={k:sample(v) for k,v in p2.items()}; plan['source_frames']=np.arange(len(new_t),dtype=int)
with np.load(B/'refined_ik/ik_plan.npz') as z: bplan={k:z[k].copy() for k in z.files}
for k,v in plan.items():
 if k in bplan and v.ndim>0 and bplan[k].ndim>0 and v.shape[0]>=82 and bplan[k].shape[0]>=82 and v.shape[1:]==bplan[k].shape[1:]:v[:82]=bplan[k][:82]
plan['source_frames']=np.arange(len(new_t),dtype=int)
try:
 sys.path.insert(0,str(EX/'scene_agile'));import replay_paired_scene as rp; plan['package_sha256']=rp.package_sha256(DST)
except Exception as e: raise RuntimeError(f'Cannot compute plan digest: {e}')
IK=DST.parent/'ik';IK.mkdir(parents=True,exist_ok=True);np.savez_compressed(IK/'ik_plan.npz',**plan)
with np.load(B/'refined/paired_targets.npz') as z: b={k:z[k].copy() for k in z.files}
checks={k:bool(np.array_equal(data[k][:82],b[k][:82])) for k in data if k in b and data[k].ndim>0 and b[k].ndim>0 and data[k].shape[0]>=82 and b[k].shape[0]>=82 and data[k].shape[1:]==b[k].shape[1:]}
with np.load(B/'refined_ik/ik_plan.npz') as z: bi={k:z[k].copy() for k in z.files}
checks_ik={k:bool(np.array_equal(plan[k][:82],bi[k][:82])) for k in plan if k in bi and np.asarray(plan[k]).ndim>0 and np.asarray(bi[k]).ndim>0 and np.asarray(plan[k]).shape[0]>=82 and np.asarray(bi[k]).shape[0]>=82 and np.asarray(plan[k]).shape[1:]==np.asarray(bi[k]).shape[1:]}
if not all(checks.values()) or not all(checks_ik.values()): raise SystemExit('B prefix was not exact after 3x retime')
ident=float(np.max(np.abs(data['T_world_pad']@data['T_pad_object']-data['T_world_object'])))
if ident>1e-9: raise SystemExit(f'pad/object transform failed {ident}')
summary={'package':str(DST),'rows':len(new_t),'source_time_step_min_max_after_F82':[float(np.diff(new_t[82:]).min()),float(np.diff(new_t[82:]).max())],'source_time_last':float(new_t[-1]),'fps':30,'physics_dt_s':.004,'expected_physics_substeps':int(np.floor(len(new_t)*250/30)),'package_sha256':str(plan['package_sha256']),'pair_sha256':hashlib.sha256((DST/'paired_targets.npz').read_bytes()).hexdigest(),'no_route_field':'base_reference_se2' not in data,'pair_prefix_exact_fields':checks,'ik_prefix_exact_fields':checks_ik,'transform_identity_max_abs':ident,'plan_rows':len(plan['source_frames']),'source_events':events,'retimed_finish_row_events':{k:finish[k] for k in events}}
(RUN/'candidate_3x_geometry_v2_prefixsafe'/'package_assertions.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
