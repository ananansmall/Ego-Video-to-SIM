import json,shutil,sys
from pathlib import Path
import numpy as np
ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper'); EX=ROOT/'examples/456483158-mobile-grasp'; RUN=EX/'runs/b-grasp-slow-carry-20261117'
C=RUN/'candidate_2x_geometry_v2_prefixsafe'; pkg=C/'package'; srcplan=RUN/'candidate_2x_geometry_v2/ik_unrouted/ik_plan.npz'; dstplan=C/'ik/ik_plan.npz'; oldplan=RUN/'candidate_2x/ik/ik_plan.npz'; B=EX/'runs/f75-source-ab-20261117/candidates/B_source_local/refined_ik/ik_plan.npz'
sys.path.insert(0,str(EX/'scene_agile')); import replay_paired_scene as rp
C.joinpath('ik').mkdir(parents=True,exist_ok=True)
shutil.copy2(srcplan,dstplan)
if rp.package_sha256(pkg)!=str(np.load(dstplan)['package_sha256']): raise SystemExit('plan/package digest mismatch')
with np.load(dstplan) as z: new={k:z[k].copy() for k in z.files}
with np.load(oldplan) as z: old={k:z[k].copy() for k in z.files}
with np.load(pkg/'paired_targets.npz') as z: t=z['source_time_frames']
cut=int(np.flatnonzero(t<=180.)[-1])+1
for k,v in new.items():
 if k in old and v.ndim>0 and old[k].ndim>0 and v.shape[0]>=cut and old[k].shape[0]>=cut and v.shape[1:]==old[k].shape[1:]: v[:cut]=old[k][:cut]
np.savez_compressed(dstplan,**new)
with np.load(B) as z: b={k:z[k].copy() for k in z.files}
with np.load(dstplan) as z: final={k:z[k].copy() for k in z.files}
checks={k:bool(np.array_equal(final[k][:82],b[k][:82])) for k in final if k in b and final[k].ndim>0 and b[k].ndim>0 and final[k].shape[0]>=82 and b[k].shape[0]>=82 and final[k].shape[1:]==b[k].shape[1:]}
if not all(checks.values()): raise SystemExit('B prefix plan mismatch')
report={'package_sha256':str(final['package_sha256']),'plan_sha256':__import__('hashlib').sha256(dstplan.read_bytes()).hexdigest(),'preserved_candidate_2x_plan_rows':[0,cut-1],'preserved_through_source_time_frame':float(t[cut-1]),'B_prefix_plan_rows':[0,81],'B_prefix_fields_exact':checks,'no_route_field_in_package':'base_reference_se2' not in np.load(pkg/'paired_targets.npz').files,'max_base_step_mm':float(np.linalg.norm(np.diff(final['base_se2'][:,:2],axis=0),axis=1).max()*1000),'max_arm_joint_step_deg':float(np.degrees(np.abs(np.diff(final['arm_joint_targets'],axis=0)).max()))}
(C/'ik/prefix_and_prefix_motion.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
