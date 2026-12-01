#!/usr/bin/env python3
import itertools, json, hashlib, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN))
import audit_f427_registration as base
# This imports and reruns the shared source-registration audit into this isolated run dir.
frames=base.accepted;train=base.train;hold=base.hold
EF=Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven')
efuv=np.load(EF/'hands/joint_uv.npy');efuv_valid=np.load(EF/'hands/joint_uv_valid.npy');Kef=np.load(EF/'camera/K_full.npy')
provenance=np.load(RUN/'hand_provenance.npz')
idx={int(f):i for i,f in enumerate(provenance['source_frame'])}
assert all(provenance['accepted_anchor_count'][idx[f],1]>0 and not provenance['missing_fill'][idx[f],1] and provenance['metric_valid'][idx[f],1] for f in frames)
moc=base.moc;ri=base.roles.index('right_wrist');
chain_names=['thumb','index','middle','ring','pinky'];chains=[np.arange(1+4*k,5+4*k) for k in range(5)]
@lru_cache(None)
def moc_frame(f,allow_gap=False):
 j0,j1,t,g=base.brack(f);assert not g or allow_gap, f
 p0=np.asarray(moc['tracker_position'][j0,ri],float);p1=np.asarray(moc['tracker_position'][j1,ri],float);p=(1-t)*p0+t*p1
 r0=np.asarray(moc['tracker_rotation'][j0,ri],float);r1=np.asarray(moc['tracker_rotation'][j1,ri],float);Rt=r0 if j0==j1 else base.rinterp(r0,r1,t)
 Rj=Rt@np.asarray(moc['attachment_rotation'][ri]).T;W=base.SIM@Rj
 wrist=base.SIM@(p-Rj@np.asarray(moc['attachment_position'][ri]))+base.origin+base.shift
 g0=np.asarray(moc['glove_right_points'][j0],float);g1=np.asarray(moc['glove_right_points'][j1],float);gp=g0 if j0==j1 else (1-t)*g0+t*g1
 return wrist,W,gp,[j0,j1,t,g]
@lru_cache(None)
def world_observations(f):
 E=base.ef_world(f);uv=np.asarray(efuv[f,1],float);good=np.asarray(efuv_valid[f,1],bool)
 return E,uv,good
def proper_fit(X,Y):
 U,S,Vt=np.linalg.svd(X.T@Y);D=np.eye(3);D[-1,-1]=np.linalg.det(Vt.T@U.T);return Vt.T@D@U.T
def candidate_map(perm,bits):
 order=[0]
 for mano_digit in range(5):
  ids=chains[perm[mano_digit]].copy()
  if bits[mano_digit]:ids=ids[::-1]
  order.extend(ids.tolist())
 return np.asarray(order,int)
def fit_for_map(order):
 X=[];Y=[]
 for f in train:
  wrist,W,gp,_=moc_frame(f);E,_,_=world_observations(f)
  mapped=gp[order];X.append(mapped-mapped[0]);Y.append((W.T@(E-E[0]).T).T)
 X=np.concatenate(X);Y=np.concatenate(Y);Q=proper_fit(X,Y)
 pred=X@Q.T;res=np.linalg.norm(pred-Y,axis=1)*1000
 return Q,{'train_relative_median_mm':float(np.median(res)),'train_relative_p95_mm':float(np.quantile(res,.95)),'train_relative_rmse_mm':float(np.sqrt(np.mean(res**2)))}
all_candidates=[]
for perm in itertools.permutations(range(5)):
 bits=(0,0,0,0,0)
 order=candidate_map(perm,bits);Q,score=fit_for_map(order)
 all_candidates.append((score['train_relative_rmse_mm'],perm,bits,order,Q,score))
all_candidates.sort(key=lambda x:x[0]);best=all_candidates[0]
identity_order=np.arange(21);Q_identity,identity_train=fit_for_map(identity_order)
def summarize(order,Q,fs):
 pts=[];pads=[];angs=[];proj=[];tips=[];grips=[];rows=[]
 for f in fs:
  wrist,W,gp,j=moc_frame(f);E,gtuv,uvok=world_observations(f);J=wrist+(W@Q@(gp[order].T)).T
  d=(J-wrist)-(E-E[0]);pts.extend((np.linalg.norm(d,axis=1)*1000).tolist())
  pp,pr,pg=base.svd_gripper_pose(J[0],J[4],J[8],'right')
  ep,er,eg=base.svd_gripper_pose(E[0],E[4],E[8],'right')
  pads.append(float(np.linalg.norm((pp-J[0])-(ep-E[0]))*1000));angs.append(float(np.degrees(Rotation.from_matrix(pr.T@er).magnitude())));grips.append(float((pg-eg)*1000))
  tips.extend([float(np.linalg.norm((J[4]-J[0])-(E[4]-E[0]))*1000),float(np.linalg.norm((J[8]-J[0])-(E[8]-E[0]))*1000)])
  camR,camC=base.camera_at(f);Xcam=(camR.T@(J-camC).T).T;K=Kef[f];q=Xcam@K.T;puv=q[:,:2]/q[:,2,None];e=np.linalg.norm(puv-gtuv,axis=1);ok=uvok&(Xcam[:,2]>0);proj.extend(e[ok].tolist())
  rows.append({'frame':int(f),'pad_relative_position_error_mm':pads[-1],'pad_orientation_error_deg':angs[-1],'jaw_width_error_mm':grips[-1],'thumb_vector_error_mm':tips[-2],'index_vector_error_mm':tips[-1],'projection_p95_px':float(np.quantile(e[ok],.95)) if ok.any() else None,'projection_joint_count':int(ok.sum())})
 return {'joint_relative_median_mm':float(np.median(pts)),'joint_relative_p95_mm':float(np.quantile(pts,.95)),'pad_relative_position_median_mm':float(np.median(pads)),'pad_relative_position_p95_mm':float(np.quantile(pads,.95)),'pad_orientation_median_deg':float(np.median(angs)),'pad_orientation_p95_deg':float(np.quantile(angs,.95)),'jaw_width_median_error_mm':float(np.median(grips)),'thumb_index_vector_median_error_mm':float(np.median(tips)),'2d_projection_p50_px':float(np.quantile(proj,.5)),'2d_projection_p95_px':float(np.quantile(proj,.95)),'frames':rows}
def axis_summary(Q,fs,order):
 rel=[]
 for f in fs:
  wrist,W,gp,j=moc_frame(f);E,_,_=world_observations(f);mapped=gp[order];X=mapped-mapped[0];Y=(W.T@(E-E[0]).T).T;Xp=(Q@X.T).T
  for tip in [4,8,12,16,20]:
   a=Xp[tip];b=Y[tip];a=a/np.linalg.norm(a);b=b/np.linalg.norm(b);rel.append(np.degrees(np.arccos(np.clip(a@b,-1,1))))
 return {'fingertip_direction_median_deg':float(np.median(rel)),'fingertip_direction_p95_deg':float(np.quantile(rel,.95))}
def describe(candidate):
 rm,perm,bits,order,Q,score=candidate
 return {'mano_to_wuji_digit_map':{chain_names[k]:chain_names[perm[k]] for k in range(5)},'reversed_wuji_chains':[chain_names[k] for k,v in enumerate(bits) if v],'wuji_point_indices_for_mano_tips':{'thumb_tip':int(order[4]),'index_tip':int(order[8]),'middle_tip':int(order[12]),'ring_tip':int(order[16]),'pinky_tip':int(order[20])},'fit_rotation_glove_to_wrist':Q.tolist(),'determinant':float(np.linalg.det(Q)),'train_fit':score,'holdout':summarize(order,Q,hold),'holdout_tip_direction':axis_summary(Q,hold,order)}
best_desc=describe(best)
identity={'mapping':'same MANO/Wuji chain order, proximal-to-distal','fit_rotation_glove_to_wrist':Q_identity.tolist(),'determinant':float(np.linalg.det(Q_identity)),'train_fit':identity_train,'holdout':summarize(identity_order,Q_identity,hold),'holdout_tip_direction':axis_summary(Q_identity,hold,identity_order)}
# Existing SMPL-X-derived glove rotation and explicit alternatives on fixed identity order.
baselineQ=base.GLOVE_R
baseline={'rotation':baselineQ.tolist(),'determinant':float(np.linalg.det(baselineQ)),'holdout':summarize(identity_order,baselineQ,hold),'holdout_tip_direction':axis_summary(baselineQ,hold,identity_order)}
def make_target(f,Q,order,allow_gap=False):
 wrist,W,gp,j=moc_frame(f,allow_gap=allow_gap);E,uv,ok=world_observations(f);J=wrist+(W@Q@(gp[order].T)).T;return J,E,uv,ok
diag=[]
for f in [405,408,411,414,417,419,420,423,426,427]:
 J,E,uv,ok=make_target(f,best[4],best[3],allow_gap=(f==427));
 d3=np.linalg.norm((J-J[0])-(E-E[0]),axis=1)*1000
 camR,camC=base.camera_at(f);xc=(camR.T@(J-camC).T).T;q=xc@Kef[f].T;puv=q[:,:2]/q[:,2,None];e=np.linalg.norm(puv-uv,axis=1);good=ok&(xc[:,2]>0)
 diag.append({'frame':f,'accepted_H_anchor':bool(f in frames),'mocap_video_id_gap':bool(base.brack(f)[3]),'mocap_rows':[int(base.brack(f)[0]),int(base.brack(f)[1])],'relative_joint_median_mm':float(np.median(d3)),'thumb_tip_vector_error_mm':float(d3[4]),'index_tip_vector_error_mm':float(d3[8]),'uv_p95_px':float(np.quantile(e[good],.95)) if good.any() else None,'best_map_pad_position_error_mm':float(np.linalg.norm((base.svd_gripper_pose(J[0],J[4],J[8],'right')[0]-J[0])-(base.svd_gripper_pose(E[0],E[4],E[8],'right')[0]-E[0]))*1000),'best_map_pad_orientation_deg':float(np.degrees(Rotation.from_matrix(base.svd_gripper_pose(J[0],J[4],J[8],'right')[1].T@base.svd_gripper_pose(E[0],E[4],E[8],'right')[1]).magnitude()))})
top=[describe(x) for x in all_candidates[:5]]
meta=json.load(open('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven/meta.json'))
out={'scope':'Right-hand Wuji glove vs MANO semantic/axis diagnostic. Training uses accepted, metric-valid, nonfilled same-side anchors F374-405; holdout F408-426. F427 is non-anchor/missing-video-ID diagnostic only. All EF3R XYZ remains native metric; no fit applied to any target package.','source_joint_contract':{'wuji_source':'EgoExplorer episode_000005 glove_right_points, 21 local points; metadata says Wuji 21-joint topology, wrist at origin, no external transform','mano_source':meta['hands']['joint_order'],'clock':'exact video_frame_index IDs; only missing frame 427 is interpolated for diagnostics'},'training_frames':train,'holdout_frames':hold,'rotation_only_fit_best_train':best_desc,'same_order_rotation_only_fit':identity,'prior_glove_rotation_baseline':baseline,'top5_train_maps_scored_on_holdout':top,'f427_and_neighbors_using_train_best':diag,'best_map_train_rank_count':len(all_candidates),'selection_rule':'minimum training relative-vector RMSE across permutation+chain-order hypotheses; holdout not used for selection; no-reflection SO(3) rotation','gate':{'same_order_full_pose_supported':bool(identity['holdout']['pad_relative_position_p95_mm']<25 and identity['holdout']['pad_orientation_p95_deg']<15),'train_selected_full_pose_supported':bool(best_desc['holdout']['pad_relative_position_p95_mm']<25 and best_desc['holdout']['pad_orientation_p95_deg']<15),'note':'Thresholds here are diagnostic decision criteria for pad pose; report raw metrics regardless. A successful geometric mapping alone does not establish contact or R1 reachability.'}}
(RUN/'f427_axis_semantics.json').write_text(json.dumps(out,indent=2)+'\n')
np.savez_compressed(RUN/'f427_axis_semantics.npz',train_frames=np.asarray(train),holdout_frames=np.asarray(hold),best_order=best[3],best_rotation=best[4],identity_rotation=Q_identity,best_train_scores=np.asarray([x[0] for x in all_candidates[:100]]),candidate_train_rank_maps=np.asarray([x[3] for x in all_candidates[:100]]),candidate_train_rank_rotations=np.asarray([x[4] for x in all_candidates[:100]]))
print(json.dumps({'train':train,'holdout':hold,'same_order_holdout':identity['holdout'],'best_train_map':best_desc['mano_to_wuji_digit_map'],'best_train_map_reversed':best_desc['reversed_wuji_chains'],'best_map_holdout':best_desc['holdout'],'gate':out['gate'],'F427':diag[-1]},indent=2))