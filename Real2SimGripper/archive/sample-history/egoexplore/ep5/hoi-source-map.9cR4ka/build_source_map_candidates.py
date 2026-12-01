#!/usr/bin/env python3
"""Side-aware EF3R MANO to R1 pad diagnostic; writes only in this isolated folder."""
import csv,hashlib,json,sys
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
RUN=Path(__file__).resolve().parent
ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
EP=ROOT/'examples/egoexplore/ep5'; BASE=EP/'replay-oven-agile.fill-high'
FIX=EP/'hoi-module-fixedep.4Uwlnf/hermite'; REG=EP/'registration-keyframes.ruwkkg2l'
MOC=Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/smplx/smplx_episode.npz')
EF=Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven')
sys.path.insert(0,str(RUN)); from cb_svd_retarget import svd_gripper_pose
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(x):
 a=np.asarray(x,float); return {'count':int(a.size),'median':float(np.median(a)),'p95':float(np.quantile(a,.95))}
def pose_err(A,B):
 return float(np.linalg.norm(A[:3,3]-B[:3,3])*1000),float(np.degrees(Rotation.from_matrix(A[:3,:3].T@B[:3,:3]).magnitude()))
frames=np.arange(303,721,dtype=np.int32); fps=29.97002997002997
d=np.load(BASE/'dense_pad_diagnostic.npz'); assert np.array_equal(d['source_frames'],frames)
camR=d['camera_world_rotation']; camC=d['camera_world_position']
xyz=np.load(EF/'hands/joint_xyz_cam.npy'); uv=np.load(EF/'hands/joint_uv.npy'); uvok=np.load(EF/'hands/joint_uv_valid.npy').astype(bool)
valid=np.load(EF/'hands/valid.npy').astype(bool); Kf=np.load(EF/'camera/K_full.npy'); ts=np.load(EF/'camera/timestamps_sec.npy')
prov=np.load(BASE/'hand_provenance.npz',allow_pickle=False); assert np.array_equal(prov['source_frame'],frames)
maprows=list(csv.DictReader(open(BASE/'frame_mapping_diagnostic.csv',newline='')))
tr=np.load(FIX/'exec_trace.npz'); assert np.array_equal(tr['source_frames'],frames)
moc=np.load(MOC,allow_pickle=True); n=len(frames); sides=('left','right'); slots={'left':0,'right':1}
T=np.repeat(np.eye(4)[None,None],n*2,axis=0).reshape(n,2,4,4); grip=np.zeros((n,2))
wr=np.zeros((n,2,3)); th=np.zeros_like(wr); ix=np.zeros_like(wr)
uvcount=np.zeros((n,2),np.int16); direct=np.zeros((n,2),bool); p50=np.full((n,2),np.nan); p95=p50.copy()
for k,f in enumerate(frames):
 for side in sides:
  s=slots[side]; X=xyz[int(f),s].astype(float); J=(camR[k]@X.T).T+camC[k]
  p,R,g=svd_gripper_pose(J[0],J[4],J[8],side)
  T[k,s,:3,:3]=R; T[k,s,:3,3]=p; grip[k,s]=g; wr[k,s]=J[0]; th[k,s]=J[4]; ix[k,s]=J[8]
  uvcount[k,s]=int(uvok[int(f),s].sum())
  direct[k,s]=bool(valid[int(f),s] and uvok[int(f),s,[0,4,8]].all() and not prov['missing_fill'][k,s])
  q=(Kf[int(f)]@X.T).T; good=uvok[int(f),s]&(q[:,2]>1e-5)
  if good.any():
   err=np.linalg.norm(q[good,:2]/q[good,2,None]-uv[int(f),s,good],axis=1)
   p50[k,s]=np.median(err); p95[k,s]=np.quantile(err,.95)
authority_side=np.array([r['human_hand'] for r in maprows]); authority_type=np.array([r['source_type'] for r in maprows]); authority_quality=np.array([r['quality'] for r in maprows])
row0=np.array([int(r['mocap_row0']) for r in maprows],np.int32); row1=np.array([int(r['mocap_row1']) for r in maprows],np.int32); alpha=np.array([float(r['alpha']) for r in maprows])
tact=np.array([[int(moc['tactile_L_L4_contact'][r].sum()),int(moc['tactile_R_L4_contact'][r].sum())] for r in row0],np.int16)
legacy=d['T_world_pad']; mask=(frames>=427)&(frames<=498)
right_delta=float(np.max(np.abs(T[mask,1]-legacy[mask]))); assert right_delta<1e-10
mask=(frames>=499)&(frames<=685); leftdp=[]; leftda=[]
for k in np.flatnonzero(mask):
 dp,da=pose_err(legacy[k],T[k,0]); leftdp.append(dp); leftda.append(da)
assert np.allclose(leftda,180.,atol=1e-5)
assert np.array_equal(authority_side,d['human_hand_side']) and np.array_equal(authority_quality,d['quality'])
np.savez_compressed(RUN/'source_to_r1_pad_candidates.npz',
 source_frames=frames,video_fps=np.array(fps),source_time_sec=frames/fps,replay_time_sec=(frames-303)/fps,physical_step_s=tr['dt'],
 T_world_pad_candidate=T,grip_opening_per_finger=grip,world_wrist=wr,world_thumb_tip=th,world_index_tip=ix,
 ef3r_valid=valid[frames],direct_keypoint_observation=direct,ef3r_uv_valid_joint_count=uvcount,
 ef3r_missing_fill=prov['missing_fill'],ef3r_fill_mode=prov['fill_mode'],ef3r_accepted_anchor_count=prov['accepted_anchor_count'],
 ef3r_raw_anchor_valid_count=prov['raw_anchor_valid_count'],ef3r_anchor_rejection_bits=prov['rejection_bits'],
 ef3r_uv_reprojection_p50_px=p50,ef3r_uv_reprojection_p95_px=p95,ef3r_timestamp_sec=ts[frames],
 selected_source_hand=authority_side,selected_source_type=authority_type,selected_source_quality=authority_quality,
 mocap_row0=row0,mocap_row1=row1,mocap_interp_alpha=alpha,tactile_L4_LR=tact)
coverage={}; trace_errors={}
for lo,hi in [(447,467),(499,520),(584,600)]:
 sl=slice(lo-303,hi-302); win={}
 for side in sides:
  s=slots[side]; anc=frames[sl][prov['accepted_anchor_count'][sl,s]>0]; p_err=[]; r_err=[]; w_err=[]
  for f in range(lo,hi+1):
   k=f-303;i=f-303; A=tr['actual_pad'][i]; dp,da=pose_err(A,T[k,s]);p_err.append(dp);r_err.append(da);w_err.append(float(np.linalg.norm(A[:3,3]-wr[k,s])*1000))
  win[side]={'valid_frames':int(valid[frames[sl],s].sum()),'uv21_frames':int((uvcount[sl,s]==21).sum()),'missing_fill_frames':int(prov['missing_fill'][sl,s].sum()),
    'direct_keypoint_frames':int(direct[sl,s].sum()),'accepted_anchor_frames':anc.astype(int).tolist(),
    'accepted_anchor_counts':prov['accepted_anchor_count'][sl,s].astype(int).tolist(),
    'tactile_L4_nonzero_frames':int((tact[sl,s]>0).sum()),'tactile_L4_counts':tact[sl,s].astype(int).tolist(),
    'same_frame_2d_reprojection_median_p50_px':float(np.nanmedian(p50[sl,s])),'same_frame_2d_reprojection_worst_p95_px':float(np.nanmax(p95[sl,s])),
    'fixture_fk_vs_candidate_position_mm':stats(p_err),'fixture_fk_vs_candidate_orientation_deg':stats(r_err),'fixture_fk_to_MANO_wrist_mm':stats(w_err),
    'safe_direct_contact_target':False}
 coverage[f'{lo}-{hi}']=win
# Exact F509 RGB; draw both EF3R hands and their side-aware pad centers for review.
full=np.load(REG/'full_ras_audit/ras_raw.npz'); ri=int(np.flatnonzero(full['source_frames']==509)[0]); rgb=full['rgb'][ri].copy(); H,W=rgb.shape[:2]; scale=np.array([W/512.,H/256.]); K=Kf[509]
def proj(X):
 q=(K@np.asarray(X).T).T; return (q[:,:2]/q[:,2,None])*scale
img=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); colors={'right':(255,160,0),'left':(255,0,255)}
projection={}; k=509-303
for side in sides:
 s=slots[side]; points=np.round(proj(xyz[509,s])).astype(int)
 for j,(x,y) in enumerate(points):
  if 0<=x<W and 0<=y<H:
   cv2.circle(img,(x,y),5 if j in (0,4,8) else 2,colors[side],-1,cv2.LINE_AA)
   if j in (0,4,8): cv2.putText(img,f'{side[0]}{j}',(x+3,y-3),cv2.FONT_HERSHEY_SIMPLEX,.38,colors[side],1,cv2.LINE_AA)
 pad_cam=camR[k].T@(T[k,s,:3,3]-camC[k]); pad_uv=np.round(proj(pad_cam[None,:])[0]).astype(int)
 x,y=pad_uv
 if 0<=x<W and 0<=y<H:
  cv2.drawMarker(img,(x,y),colors[side],cv2.MARKER_CROSS,17,2,cv2.LINE_AA)
  cv2.putText(img,f'{side[0]} pad candidate', (x+7,y+14),cv2.FONT_HERSHEY_SIMPLEX,.4,colors[side],1,cv2.LINE_AA)
 projection[side]={'wrist_uv_px':points[0].tolist(),'thumb_tip_uv_px':points[4].tolist(),'index_tip_uv_px':points[8].tolist(),'pad_candidate_uv_px':pad_uv.tolist()}
# Project the actual executed R1 FK pad pose with the same old-scene camera C/R.
A=tr['actual_pad'][k]; o=A[:3,3]; cam_o=camR[k].T@(o-camC[k]); o_uv=np.round(proj(cam_o[None,:])[0]).astype(int)
if 0<=o_uv[0]<W and 0<=o_uv[1]<H:
 cv2.circle(img,tuple(o_uv),7,(255,255,255),2,cv2.LINE_AA)
 cv2.putText(img,'R1 actual', (int(o_uv[0])+8,int(o_uv[1])-8),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
triad={}; axis_colors={'x':(0,0,255),'y':(0,255,0),'z':(255,0,0)}
for axis,name in enumerate(('x','y','z')):
 endpoint=o+.06*A[:3,axis]; c0=camR[k].T@(o-camC[k]); c1=camR[k].T@(endpoint-camC[k])
 uv0=np.round(proj(c0[None,:])[0]).astype(int); uv1=np.round(proj(c1[None,:])[0]).astype(int)
 cv2.line(img,tuple(uv0),tuple(uv1),axis_colors[name],2,cv2.LINE_AA)
 cv2.putText(img,name,tuple(uv1+np.array([2,-2])),cv2.FONT_HERSHEY_SIMPLEX,.42,axis_colors[name],1,cv2.LINE_AA)
 triad[name+'_endpoint_uv_px']=uv1.tolist()
projection['actual_R1_pad']={'origin_world_m':o.tolist(),'origin_uv_px':o_uv.tolist(),'axis_length_m':.06,**triad}
cv2.putText(img,'F509 source RGB | candidate hands + actual R1 FK triad (x red, y green, z blue)',(10,22),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
cv2.imwrite(str(RUN/'F509_source_both_hands_and_pad_candidates.png'),img)
reg=json.loads((REG/'camera_mount_local_floor_1.json').read_text()); scene=json.loads((EP/'replay-next.e5kCas/scene_assets/scene_audit.json').read_text())
reg_frames=np.asarray(reg['source_frames']); camera_bracket={}
for f in (508,518):
 j=int(np.flatnonzero(reg_frames==f)[0])
 camera_bracket[str(f)]={'exact_ras_keyframe':True,'position_registration_residual_mm':float(reg['position_error_mm'][j]),'orientation_registration_residual_deg':float(reg['orientation_error_deg'][j])}
camera_bracket['509_interpolation']={'bracket':[508,518],'alpha':.1,'exact_local_floor_ras_pose_at_509':False,'interpolation_error_at_509':'unmeasured; no exact local_floor RAS keyframe at F509'}
ins=[BASE/'dense_pad_diagnostic.npz',BASE/'hand_provenance.npz',BASE/'frame_mapping_diagnostic.csv',REG/'ras_raw.npz',REG/'camera_mount_local_floor_1.json',
 EF/'hands/joint_xyz_cam.npy',EF/'hands/joint_uv.npy',EF/'hands/joint_uv_valid.npy',EF/'hands/valid.npy',EF/'camera/K_full.npy',EF/'camera/timestamps_sec.npy',MOC,FIX/'exec_trace.npz',RUN/'cb_svd_retarget.py',RUN/'build_source_map_candidates.py',RUN/'f427_registration_input.json']
hold=json.load(open(RUN/'f427_registration_input.json'))
report={'scope':'Isolated side-aware source candidate artifact; no shared source modified; no new physics replay.',
 'status':'direct_contact_mapping_blocked','candidate_npz':'source_to_r1_pad_candidates.npz','frames':[303,720],'fps':fps,
 'camera_map':{'registration':str(REG/'camera_mount_local_floor_1.json'),'scale':reg['scale'],'rotation':reg['rotation'],'translation':reg['translation'],'scene_shift_xy':scene['world_shift_xy'],'basis':'old local_floor_1 replay scene; no stage2/full-RAS world blend'},
 'frame_mapping':'EF3R index equals exact source frame; original mocap row0,row1,alpha and selected source/side/quality are retained in NPZ.',
 'pose_semantics':'MANO 0 wrist,4 thumb tip,8 index tip -> existing SVD R1 pad center; x wrist-to-fingertip midpoint, y jaw axis, z proper axis. Human hand side controls chirality; the physical robot remains the same right R1 gripper and fixed bottle-frame T_pad_object.',
 'side_prefix_regression':{'right_427_498_max_delta_vs_original_m':right_delta,'left_499_685_correct_vs_old_wrong_prefix_position_mm':stats(leftdp),'left_499_685_correct_vs_old_wrong_prefix_orientation_deg':stats(leftda),'source_side_and_quality_unchanged':True,'assertions_passed':True},
 'same_side_right_registration_holdout':{'fit_type':hold['rigid_fit']['fit_type'],'training_frames':hold['training_accepted_frames'],'heldout_frames':hold['heldout_accepted_frames'],'before_holdout':hold['before_fit']['holdout'],'after_holdout':hold['after_fit']['holdout'],'position_fit_justified':hold['rigid_fit']['position_fit_justified_on_holdout'],'full_pose_fit_justified':hold['rigid_fit']['full_pose_fit_justified_on_holdout']},
 'coverage_and_fixture_readback':coverage,
 'contact_gate':{'F499_520_right':'visible and direct; F509 right has no tactile and thumb is >34 mm from flask; not a contact target.',
 'F499_520_left':'human-left L4 tactile is evidence, but all 22 left EF3R frames are missing_fill; not a valid hand target and not a reason to change R1 hand.',
 'F584_600':'left direct anchors exist, but tactile continues past visible release; do not gate R1 release from this alone.',
 'safe_use':'retain calibrated fixed T_pad_object and closed aperture through carry; open only on measured R1 support/load gate. No source candidate is marked safe for contact.'},
 'f509_overlay':{'file':'F509_source_both_hands_and_pad_candidates.png','source_frame':509,'rgb_size':[W,H],'uv_scale_xy':scale.tolist(),'right_direct':bool(direct[509-303,1]),'left_missing_fill':bool(prov['missing_fill'][509-303,0]),'projection_coordinates_px':projection,'camera_bracket_quality':camera_bracket},
 'inputs_sha256':{str(p):sha(p) for p in ins}}
(RUN/'source_map_summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
