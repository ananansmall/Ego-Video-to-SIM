#!/usr/bin/env python3
import json,hashlib,csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
RUN=ROOT/'examples/egoexplore/ep5/replay-oven-agile.fill-high'
EP=ROOT/'examples/egoexplore/ep5'
REGDIR=EP/'registration-keyframes.ruwkkg2l'
MOC=Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/smplx/smplx_episode.npz')
EF=Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven')
PROV=RUN/'hand_provenance.npz'
SIM=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
GLOVE_R=Rotation.from_matrix(np.array([[-.0921,.115,.9891],[-.1411,-.9848,.1014],[.9857,-.1302,.1069]])).as_matrix()
sys_path=str(RUN)
import sys
sys.path.insert(0,sys_path)
from cb_svd_retarget import svd_gripper_pose
reg=json.loads((REGDIR/'camera_mount_local_floor_1.json').read_text())
shift=np.r_[np.asarray(json.loads((EP/'replay-next.e5kCas/scene_assets/scene_audit.json').read_text())['world_shift_xy']),0.]
moc=np.load(MOC); ids=moc['video_frame_index'].astype(int); offsets=moc['video_time_offset_s'].astype(float)
origin=np.array([0.,0.,-float(moc['ground_y_m'])]); roles=list(moc['tracker_roles']); ri=roles.index('right_wrist'); cami=roles.index('camera') if 'camera' in roles else 0
row_for={}
for f in np.unique(ids):
 rows=np.flatnonzero(ids==f);row_for[int(f)]=int(rows[np.argmin(np.abs(offsets[rows]))])
def brack(f):
 if f in row_for: return row_for[f],row_for[f],0.,False
 lows=ids[ids<f]; highs=ids[ids>f]
 f0,f1=int(lows.max()),int(highs.min());return row_for[f0],row_for[f1],(f-f0)/(f1-f0),True
def rinterp(A,B,t):return Slerp([0.,1.],Rotation.from_matrix([A,B]))([t]).as_matrix()[0]
def moc_sample(key,f,role=None,rot=False):
 i,j,t,g=brack(f);A=moc[key][i];B=moc[key][j]
 if role is not None:A,B=A[role],B[role]
 if i==j:return A.astype(float),i,j,t,g
 return (rinterp(A,B,t) if rot else ((1-t)*A+t*B)),i,j,t,g
def headcam(f):
 p,*_=moc_sample('tracker_position',f,0);rr,*_=moc_sample('tracker_rotation',f,0,True)
 RH=SIM@rr;CH=p@SIM.T+origin
 return RH@np.asarray(reg['camera_mount']), CH+RH@np.asarray(reg['lever'])+shift
ras=np.load(REGDIR/'ras_raw.npz');rasf=ras['source_frames'].astype(int)
Rmap=np.asarray(reg['rotation']);tmap=np.asarray(reg['translation']);scale=float(reg['scale'])
dR=[];dC=[]
for f,w in zip(rasf,ras['w2c']):
 Rc=w[:3,:3].T;Cc=-Rc@w[:3,3];Rworld=Rmap@Rc;Cworld=scale*(Rmap@Cc)+tmap+shift
 Rh,Ch=headcam(int(f));dR.append(Rworld@Rh.T);dC.append(Cworld-Ch)
order=np.argsort(rasf);kf=rasf[order];dR=np.asarray(dR)[order];dC=np.asarray(dC)[order]
assert kf[0]<=303 and kf[-1]>=745 and 418 in kf and 430 in kf and 745 in kf
Rs=Slerp(kf.astype(float),Rotation.from_matrix(dR));
def camera_at(f):
 Rh,Ch=headcam(f);drot=Rs([float(f)]).as_matrix()[0];dt=np.array([np.interp(float(f),kf,dC[:,x]) for x in range(3)])
 return drot@Rh, Ch+dt
efj=np.load(EF/'hands/joint_xyz_cam.npy');valid=np.load(EF/'hands/valid.npy')
with np.load(PROV) as z:
 provf=z['source_frame'];acc=z['accepted_anchor_count'][:,1].astype(bool);fill=z['missing_fill'][:,1];
prov_idx={int(f):i for i,f in enumerate(provf)}
accepted=[int(f) for i,f in enumerate(provf) if acc[i] and not fill[i] and 374<=f<=426 and f in row_for and valid[f,1]]
train=[f for f in accepted if f<=405];hold=[f for f in accepted if f>=408]
assert len(train)>=8 and len(hold)>=5,(train,hold)
attpos=np.asarray(moc['attachment_position']);attrot=np.asarray(moc['attachment_rotation'])
def mocap_world(f):
 i,j,t,g=brack(f);p0=moc['tracker_position'][i,ri].astype(float);p1=moc['tracker_position'][j,ri].astype(float)
 R0=moc['tracker_rotation'][i,ri].astype(float);R1=moc['tracker_rotation'][j,ri].astype(float)
 pt=(1-t)*p0+t*p1;Rt=R0 if i==j else rinterp(R0,R1,t);Rj=Rt@attrot[ri].T;Pj=pt-Rj@attpos[ri]
 gp=moc['glove_right_points'][i].astype(float) if i==j else (1-t)*moc['glove_right_points'][i]+t*moc['glove_right_points'][j]
 Jr=Pj+np.einsum('ij,kj->ki',Rj@GLOVE_R,gp)
 return (SIM@Jr.T).T+origin+shift, [i,j,t,g]
def ef_world(f):
 ix=int(np.flatnonzero(rasf==f)[0]) if f in rasf else None
 if ix is not None:
  w=ras['w2c'][ix];Rc=w[:3,:3].T;Cc=-Rc@w[:3,3];Rw=Rmap@Rc;Cw=scale*(Rmap@Cc)+tmap+shift
 else:Rw,Cw=camera_at(f)
 X=efj[f,1].astype(float)
 return (Rw@X.T).T+Cw
def pad(J):
 p,R,gap=svd_gripper_pose(J[0],J[4],J[8],'right');return p,R,float(gap)
data={}
for f in accepted:
 M,mrows=mocap_world(f);E=ef_world(f); data[f]=(M,E,mrows)
def errstats(frames,transform=None):
 pts=[];pads=[];angs=[];tips=[]
 for f in frames:
  M,E,_=data[f]
  if transform is not None:E=(transform[0]@E.T).T+transform[1]
  pts.append(np.linalg.norm(M-E,axis=1)*1000)
  pm,rm,_=pad(M);pe,re,_=pad(E);pads.append(np.linalg.norm(pm-pe)*1000);angs.append(np.degrees(Rotation.from_matrix(rm.T@re).magnitude()))
  tips.extend([np.linalg.norm(M[j]-E[j])*1000 for j in (4,8)])
 v=np.concatenate(pts);return {'frames':len(frames),'joint_median_mm':float(np.median(v)),'joint_p95_mm':float(np.quantile(v,.95)),'pad_median_mm':float(np.median(pads)),'pad_p95_mm':float(np.quantile(pads,.95)),'pad_orientation_median_deg':float(np.median(angs)),'pad_orientation_p95_deg':float(np.quantile(angs,.95)),'thumb_index_tip_median_mm':float(np.median(tips)),'thumb_index_tip_p95_mm':float(np.quantile(tips,.95))}
# Fit one proper rigid transform EF3R->mocap on accepted training anchors only.
X=np.concatenate([data[f][1] for f in train]);Y=np.concatenate([data[f][0] for f in train]);mx=X.mean(0);my=Y.mean(0)
U,S,Vt=np.linalg.svd((X-mx).T@(Y-my));D=np.eye(3);D[-1,-1]=np.linalg.det(U@Vt);Rfit=Vt.T@D@U.T;tfit=my-Rfit@mx
def errstats_wrist(frames):
 w=[];rel=[];pads=[];angs=[];tips=[]
 for f in frames:
  M,E,_=data[f];w.append(np.linalg.norm(M[0]-E[0])*1000);Mc=M-M[0];Ec=E-E[0]
  rel.append(np.linalg.norm(Mc-Ec,axis=1)*1000);pm,rm,_=pad(Mc);pe,re,_=pad(Ec);pads.append(np.linalg.norm(pm-pe)*1000);angs.append(np.degrees(Rotation.from_matrix(rm.T@re).magnitude()))
  tips.extend([np.linalg.norm(Mc[j]-Ec[j])*1000 for j in (4,8)])
 r=np.concatenate(rel);return {'wrist_origin_median_mm':float(np.median(w)),'wrist_origin_p95_mm':float(np.quantile(w,.95)),'wrist_centered_joint_median_mm':float(np.median(r)),'wrist_centered_joint_p95_mm':float(np.quantile(r,.95)),'wrist_centered_pad_median_mm':float(np.median(pads)),'wrist_centered_pad_p95_mm':float(np.quantile(pads,.95)),'wrist_centered_pad_orientation_median_deg':float(np.median(angs)),'wrist_centered_pad_orientation_p95_deg':float(np.quantile(angs,.95)),'wrist_centered_thumb_index_tip_median_mm':float(np.median(tips)),'wrist_centered_thumb_index_tip_p95_mm':float(np.quantile(tips,.95))}
wrist_norm_train=errstats_wrist(train);wrist_norm_hold=errstats_wrist(hold)
before_train=errstats(train);before_hold=errstats(hold);after_train=errstats(train,(Rfit,tfit));after_hold=errstats(hold,(Rfit,tfit))
JAW_FLIP=np.diag([1.,-1.,-1.])
def jaw_gauge(frames,apply_fit=False):
 direct=[];flipped=[]
 for f in frames:
  M,E,_=data[f];_,Rm,_=pad(M);_,Re,_=pad(E)
  if apply_fit:Re=Rfit@Re
  direct.append(np.degrees(Rotation.from_matrix(Rm.T@Re).magnitude()))
  flipped.append(np.degrees(Rotation.from_matrix(Rm.T@Re@JAW_FLIP).magnitude()))
 return {'direct_median_deg':float(np.median(direct)),'direct_p95_deg':float(np.quantile(direct,.95)),'jaw_flip_median_deg':float(np.median(flipped)),'jaw_flip_p95_deg':float(np.quantile(flipped,.95))}
jaw_fit={'train':jaw_gauge(train),'holdout':jaw_gauge(hold),'holdout_after_rigid':jaw_gauge(hold,True)}
def frame_data(f):
 M,rows=mocap_world(f);E=ef_world(f);pm,rm,gm=pad(M);pe,re,ge=pad(E);mids=rows
 return {'frame':f,'mocap_row_bracket':[int(mids[0]),int(mids[1])],'mocap_gap_interpolated':bool(mids[3]),'accepted_H_anchor':bool(prov_idx.get(f,-1)>=0 and acc[prov_idx[f]]),'joint_mm':(np.linalg.norm(M-E,axis=1)*1000).tolist(),'pad_position_mm':float(np.linalg.norm(pm-pe)*1000),'pad_orientation_deg':float(np.degrees(Rotation.from_matrix(rm.T@re).magnitude())),'thumb_tip_mm':float(np.linalg.norm(M[4]-E[4])*1000),'index_tip_mm':float(np.linalg.norm(M[8]-E[8])*1000),'mocap_pad':pm.tolist(),'ef3r_pad':pe.tolist(),'mocap_grip_m':gm,'ef3r_grip_m':ge}
target_frames=[405,408,411,414,417,419,420,423,426,427]
records=[]
for f in target_frames:
 if f in data:records.append(frame_data(f))
 else:
  M,mrows=mocap_world(f);E=ef_world(f);pm,rm,gm=pad(M);pe,re,ge=pad(E)
  # F427 is video-frame-ID-missing and not an accepted hand anchor; report only as diagnostic.
  records.append({'frame':f,'mocap_row_bracket':[int(mrows[0]),int(mrows[1])],'mocap_gap_interpolated':bool(mrows[3]),'accepted_H_anchor':False,'joint_mm':(np.linalg.norm(M-E,axis=1)*1000).tolist(),'pad_position_mm':float(np.linalg.norm(pm-pe)*1000),'pad_orientation_deg':float(np.degrees(Rotation.from_matrix(rm.T@re).magnitude())),'thumb_tip_mm':float(np.linalg.norm(M[4]-E[4])*1000),'index_tip_mm':float(np.linalg.norm(M[8]-E[8])*1000),'mocap_pad':pm.tolist(),'ef3r_pad':pe.tolist(),'mocap_grip_m':gm,'ef3r_grip_m':ge})
def stepseq(track):
 out=[]
 for a,b in zip(track[:-1],track[1:]):out.append(float(np.linalg.norm(b-a)*1000))
 return out
steps={}
for f0,f1 in [(426,427),(427,428)]:
 M0,mr0=mocap_world(f0);M1,mr1=mocap_world(f1);E0=ef_world(f0);E1=ef_world(f1)
 steps[f'{f0}-{f1}']={'mocap_pad_step_mm':float(np.linalg.norm(pad(M1)[0]-pad(M0)[0])*1000),'ef3r_pad_step_mm':float(np.linalg.norm(pad(E1)[0]-pad(E0)[0])*1000),'mocap_rows':[[int(mr0[0]),int(mr0[1])],[int(mr1[0]),int(mr1[1])]],'mocap_interpolated':[bool(mr0[3]),bool(mr1[3])]}
M427,mr427=mocap_world(427);E427=ef_world(427);EF427=(Rfit@E427.T).T+tfit
pm,rm,gm=pad(M427);pe,re,ge=pad(E427);pc,rc,gc=pad(EF427);flip427=float(np.degrees(Rotation.from_matrix(rm.T@re@JAW_FLIP).magnitude()));flip427_after=float(np.degrees(Rotation.from_matrix(rm.T@rc@JAW_FLIP).magnitude()))
boundary_f427={'accepted_H_anchor':False,'mocap_video_id_gap_interpolated':bool(mr427[3]),'mocap_row_bracket':[int(mr427[0]),int(mr427[1])],'jaw_flip_orientation_before_deg':flip427,'jaw_flip_orientation_after_train_fit_deg':flip427_after,'wrist_origin_residual_mm':float(np.linalg.norm(M427[0]-E427[0])*1000),'wrist_centered_thumb_tip_residual_mm':float(np.linalg.norm((M427[4]-M427[0])-(E427[4]-E427[0]))*1000),'wrist_centered_index_tip_residual_mm':float(np.linalg.norm((M427[8]-M427[0])-(E427[8]-E427[0]))*1000),'before_fit':{'joint_median_mm':float(np.median(np.linalg.norm(M427-E427,axis=1)*1000)),'pad_position_mm':float(np.linalg.norm(pm-pe)*1000),'pad_orientation_deg':float(np.degrees(Rotation.from_matrix(rm.T@re).magnitude())),'thumb_tip_mm':float(np.linalg.norm(M427[4]-E427[4])*1000),'index_tip_mm':float(np.linalg.norm(M427[8]-E427[8])*1000)},'after_train_fit':{'joint_median_mm':float(np.median(np.linalg.norm(M427-EF427,axis=1)*1000)),'pad_position_mm':float(np.linalg.norm(pm-pc)*1000),'pad_orientation_deg':float(np.degrees(Rotation.from_matrix(rm.T@rc).magnitude())),'thumb_tip_mm':float(np.linalg.norm(M427[4]-EF427[4])*1000),'index_tip_mm':float(np.linalg.norm(M427[8]-EF427[8])*1000)}}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
out={'scope':'Held-out same-side right registration; EF3R XYZ is native metric and unscaled. Camera correction uses exact local_floor_1 registration and all real RAS keyframes, including outside-replay F745. F427 is reported as interpolated video-ID gap, not accepted hand truth.','ras_keyframes_used':kf.astype(int).tolist(),'f427_camera_bracket':[int(kf[np.searchsorted(kf,427)-1]),int(kf[np.searchsorted(kf,427)])],'accepted_overlap_frames':accepted,'training_accepted_frames':train,'heldout_accepted_frames':hold,'rigid_fit':{'fit_type':'one proper SE3, EF3R world points to mocap glove world; no scale; column-vector convention R=Vt.T@D@U.T','R':Rfit.tolist(),'t_m':tfit.tolist(),'position_fit_justified_on_holdout':bool(after_hold['joint_p95_mm']<before_hold['joint_p95_mm'] and after_hold['pad_p95_mm']<before_hold['pad_p95_mm']), 'full_pose_fit_justified_on_holdout':bool(after_hold['joint_p95_mm']<before_hold['joint_p95_mm'] and after_hold['pad_p95_mm']<before_hold['pad_p95_mm'] and after_hold['pad_orientation_p95_deg']<=before_hold['pad_orientation_p95_deg']), 'training_selection':'accepted H anchor, metric_valid, and not missing_fill'},'before_fit':{'train':before_train,'holdout':before_hold},'after_fit':{'train':after_train,'holdout':after_hold},'per_source_wrist_normalized':{'train':wrist_norm_train,'holdout':wrist_norm_hold},'symmetric_jaw_gauge_diagnostic_only':jaw_fit,'boundary_frames':records,'f427_boundary':boundary_f427,'frame_step_comparison':steps,'inputs_sha256':{'mocap':sha(MOC),'ras_raw':sha(REGDIR/'ras_raw.npz'),'registration':sha(REGDIR/'camera_mount_local_floor_1.json'),'ef3r_xyz':sha(EF/'hands/joint_xyz_cam.npy'),'hand_provenance':sha(PROV)}}
(RUN/'f427_registration_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
np.savez_compressed(RUN/'f427_registration_residuals.npz',accepted_frames=np.asarray(accepted),train_frames=np.asarray(train),holdout_frames=np.asarray(hold),R_fit=Rfit,t_fit=tfit,source_frames=np.asarray([x['frame'] for x in records]),pad_position_mm=np.asarray([x['pad_position_mm'] for x in records]),pad_orientation_deg=np.asarray([x['pad_orientation_deg'] for x in records]),thumb_tip_mm=np.asarray([x['thumb_tip_mm'] for x in records]),index_tip_mm=np.asarray([x['index_tip_mm'] for x in records]))
print(json.dumps(out,indent=2))