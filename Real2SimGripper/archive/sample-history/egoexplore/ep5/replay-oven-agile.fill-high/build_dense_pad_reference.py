#!/usr/bin/env python3
"""Build a source-indexed R1 pad/grip candidate from gloves and EF3R camera hands."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper"); RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN))
from cb_svd_retarget import svd_gripper_pose
EP=ROOT/"examples/egoexplore/ep5"; REGDIR=EP/"registration-keyframes.ruwkkg2l"
MOC=Path("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/smplx/smplx_episode.npz")
EF=Path("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven")
PACKAGE=ROOT/"examples/egoexplore/ep5/replay-next.e5kCas/refined"; FRAMES=np.arange(303,721); FPS=29.97002997002997
SIM=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
glove_R={
 "left":Rotation.from_matrix(np.array([[.0717,.1236,-.9897],[-.133,.9846,.1133],[.9885,.1235,.087]])).as_matrix(),
 "right":Rotation.from_matrix(np.array([[-.0921,.115,.9891],[-.1411,-.9848,.1014],[.9857,-.1302,.1069]])).as_matrix()}
reg=json.loads((REGDIR/"camera_mount_local_floor_1.json").read_text())
audit=json.loads((EP/"replay-next.e5kCas/scene_assets/scene_audit.json").read_text())
shift=np.r_[np.asarray(audit["world_shift_xy"]),0.]
moc=np.load(MOC); ids=moc["video_frame_index"].astype(int); offsets=moc["video_time_offset_s"].astype(float)
origin=np.array([0.,0.,-float(moc["ground_y_m"])])
row_for={}
for f in np.unique(ids):
 c=np.flatnonzero(ids==f); row_for[int(f)]=int(c[np.argmin(np.abs(offsets[c]))])
def bracket(f):
 if f in row_for: j=row_for[f]; return j,j,0.,False
 lo=ids[ids<f]; hi=ids[ids>f]
 if not len(lo) or not len(hi): raise ValueError(f"no source ID bracket for {f}")
 f0,f1=int(lo.max()),int(hi.min()); return row_for[f0],row_for[f1],(f-f0)/(f1-f0),True
def rot_interp(a,b,t): return Slerp([0.,1.],Rotation.from_matrix([a,b]))([t]).as_matrix()[0]
def sample(key,f,role=None,rotation=False):
 j0,j1,t,gap=bracket(f); a,b=moc[key][j0],moc[key][j1]
 if role is not None: a,b=a[role],b[role]
 value=a.copy() if j0==j1 else (rot_interp(a,b,t) if rotation else (1-t)*a+t*b)
 return value,j0,j1,t,gap
def headcam(f):
 p,*_=sample("tracker_position",f,role=0)
 rawR,*_=sample("tracker_rotation",f,role=0,rotation=True)
 Rhead=SIM@rawR; Chead=p@SIM.T+origin
 return Rhead@np.asarray(reg["camera_mount"]),Chead+Rhead@np.asarray(reg["lever"])+shift
# Exact same-source camera keyframes in accepted local-floor registration.
ras=np.load(REGDIR/"ras_raw.npz"); ras_frames=ras["source_frames"].astype(int)
Rmap=np.asarray(reg["rotation"]); tmap=np.asarray(reg["translation"]); smap=float(reg["scale"])
dR=[];dC=[]
for f,w in zip(ras_frames,ras["w2c"]):
 Rras=w[:3,:3].T; Cras=-Rras@w[:3,3]
 Rworld=Rmap@Rras; Cworld=smap*(Rmap@Cras)+tmap+shift
 Rh,Ch=headcam(int(f))
 dR.append(Rworld@Rh.T); dC.append(Cworld-Ch)
order=np.argsort(ras_frames); kf=ras_frames[order]; dR=np.asarray(dR)[order]; dC=np.asarray(dC)[order]
deltaR=Slerp(kf.astype(float),Rotation.from_matrix(dR))(FRAMES.astype(float)).as_matrix()
deltaC=np.column_stack([np.interp(FRAMES,kf,dC[:,i]) for i in range(3)])
head_R=[];head_C=[];rowmap=[]
for f in FRAMES:
 Rh,Ch=headcam(int(f)); head_R.append(Rh);head_C.append(Ch);rowmap.append(bracket(int(f)))
head_R=np.asarray(head_R);head_C=np.asarray(head_C)
camR=deltaR@head_R; camC=head_C+deltaC
efj=np.load(EF/"hands/joint_xyz_cam.npy"); efuv=np.load(EF/"hands/joint_uv.npy")
efuv_valid=np.load(EF/"hands/joint_uv_valid.npy"); efvalid=np.load(EF/"hands/valid.npy")
with np.load(RUN/"hand_provenance.npz",allow_pickle=False) as provenance:
 if not np.array_equal(provenance["source_frame"],FRAMES) or not np.array_equal(provenance["metric_valid"],efvalid[FRAMES]):
  raise ValueError("Hand provenance does not match EF3R source frames and validity")
 hand_quality={name:provenance[name] for name in provenance.files if name!="source_frame"}
moc_quality=json.load(open("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/quality/quality.json"))
# Right wrist native stream is quality-backed only through F427; after that its
# exported rows are interpolation across a 10.5s sensor gap. Use camera hands.
roles=list(moc["tracker_roles"]); assert roles.index("right_wrist")==2 and roles.index("left_wrist")==1
att_pos=np.asarray(moc["attachment_position"]);att_rot=np.asarray(moc["attachment_rotation"])
T=np.repeat(np.eye(4)[None],len(FRAMES),axis=0);grip=np.zeros((len(FRAMES),2))
hands=[];sources=[];qualities=[];sides=[];worldj=[];rowbr=[];alpha=[]
for k,f in enumerate(FRAMES):
 if f<=426: side,slot,src="right",1,"mocap_glove"
 elif f<=498: side,slot,src="right",1,"ef3r_camera"
 elif f<=685: side,slot,src="left",0,"ef3r_camera"
 else: side,slot,src="left",0,"mocap_glove"
 if src=="ef3r_camera" and not efvalid[f,slot]: raise ValueError(f"invalid EF3R {side} at {f}")
 j0,j1,t,gap=rowmap[k];rowbr.append([j0,j1]);alpha.append(t)
 if src=="mocap_glove":
  role=roles.index(f"{side}_wrist")
  p0=moc["tracker_position"][j0,role].astype(float);p1=moc["tracker_position"][j1,role].astype(float)
  R0=moc["tracker_rotation"][j0,role].astype(float);R1=moc["tracker_rotation"][j1,role].astype(float)
  pt=(1-t)*p0+t*p1; Rt=R0 if j0==j1 else rot_interp(R0,R1,t)
  Rj=Rt@att_rot[role].T; Pj=pt-Rj@att_pos[role]
  gp=moc[f"glove_{side}_points"][j0].astype(float) if j0==j1 else (1-t)*moc[f"glove_{side}_points"][j0]+t*moc[f"glove_{side}_points"][j1]
  Jr=Pj+np.einsum("ij,kj->ki",Rj@glove_R[side],gp)
  J=(SIM@Jr.T).T+origin+shift
  quality="interpolated_video_id_gap" if gap else "observed_mocap_glove"
 else:
  Jcam=efj[f,slot].astype(float); J=(camR[k]@Jcam.T).T+camC[k]
  if hand_quality["missing_fill"][k,slot]:
   quality="ef3r_missing_fill"
  elif hand_quality["accepted_anchor_count"][k,slot]:
   quality="ef3r_accepted_anchor"
  else:
   quality="ef3r_temporal_estimate"
 p,R,jv=svd_gripper_pose(J[0],J[4],J[8],"right")
 T[k,:3,:3]=R;T[k,:3,3]=p;grip[k]=jv
 worldj.append(J);hands.append(side);sources.append(src);qualities.append(quality);sides.append(side)
# Reproject candidate hand joints into the RAS 720x368 view and compare to
# EF3R's 512x256 2D observations after an explicit pixel scale conversion.
K=np.asarray(ras["K_mean"],float); Kef=np.load(EF/"camera/K_full.npy")
errors={src:{side:[] for side in ("left","right")} for src in sorted(set(sources))}
for k,f in enumerate(FRAMES):
 slot=0 if sides[k]=="left" else 1
 if not efvalid[f,slot]: continue
 good=efuv_valid[f,slot].astype(bool)
 if not good.any(): continue
 Xcam=(camR[k].T@(worldj[k]-camC[k]).T).T;z=Xcam[:,2]
 good &= z>1e-5
 Kf=Kef[f]; uv=np.column_stack([Kf[0,0]*Xcam[:,0]/z+Kf[0,2],Kf[1,1]*Xcam[:,1]/z+Kf[1,2]])
 gt=efuv[f,slot]
 err=np.linalg.norm(uv[good]-gt[good],axis=1)
 errors[sources[k]][sides[k]].extend(err.tolist())
out=RUN/"dense_pad_diagnostic.npz"
# This hard-source-switch run characterizes boundary failure. Its output is an
# observation diagnostic and cannot be passed to the contact/replay entrypoint.
selected_slots=np.array([int(side=="right") for side in sides])
selected_quality={name:values[np.arange(len(FRAMES)),selected_slots] if values.ndim==2 else values
                  for name,values in hand_quality.items()}
np.savez_compressed(out,source_frames=FRAMES,video_fps=FPS,T_world_pad=T,grip=grip,
 world_hand_joints=np.asarray(worldj),hand_source=np.asarray(sources),human_hand_side=np.asarray(sides),
 quality=np.asarray(qualities),mocap_row_brackets=np.asarray(rowbr),mocap_interp_alpha=np.asarray(alpha),
 camera_world_rotation=camR,camera_world_position=camC,
 **{f"ef3r_{name}":values for name,values in selected_quality.items()})
with open(RUN/"frame_mapping_diagnostic.csv","w",newline="") as f:
 w=csv.writer(f);w.writerow(["source_frame","source_type","human_hand","quality","mocap_row0","mocap_row1","alpha","ef3r_selected_hand_valid","ef3r_missing_fill","ef3r_fill_mode","ef3r_accepted_anchor_count","ef3r_anchor_rejection_bits","tactile_L_L4","tactile_R_L4"])
 for k,F in enumerate(FRAMES):
  j0,j1=rowbr[k];slot=0 if sides[k]=="left" else 1
  w.writerow([int(F),sources[k],sides[k],qualities[k],j0,j1,alpha[k],bool(efvalid[F,slot]),
   bool(selected_quality["missing_fill"][k]),int(selected_quality["fill_mode"][k]),
   int(selected_quality["accepted_anchor_count"][k]),int(selected_quality["rejection_bits"][k]),
   int(moc["tactile_L_L4_contact"][j0].sum()),int(moc["tactile_R_L4_contact"][j0].sum())])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def summary(arr):
 a=np.asarray(arr);return {"count":len(a),"median_px":float(np.median(a)) if len(a) else None,"p95_px":float(np.quantile(a,.95)) if len(a) else None}
# Source switches are explicit discontinuities to review before consuming targets.
switches=[]
for k in range(1,len(FRAMES)):
 if sources[k]!=sources[k-1] or sides[k]!=sides[k-1]:
  dp=float(np.linalg.norm(T[k,:3,3]-T[k-1,:3,3])*1000)
  da=float(np.degrees((Rotation.from_matrix(T[k-1,:3,:3].T@T[k,:3,:3])).magnitude()))
  switches.append({"source_frame":int(FRAMES[k]),"from":sources[k-1]+"/"+sides[k-1],"to":sources[k]+"/"+sides[k],"position_jump_mm":dp,"orientation_jump_deg":da,"grip_jump_m":float(np.max(np.abs(grip[k]-grip[k-1])))})
audit={"frames":[303,720],"count":len(FRAMES),
 "source_counts":{s:int(np.sum(np.asarray(sources)==s)) for s in sorted(set(sources))},
 "quality_counts":{s:int(np.sum(np.asarray(qualities)==s)) for s in sorted(set(qualities))},
 "reprojection_to_ef3r_uv_by_source_and_hand":{src:{side:summary(values) for side,values in by.items()} for src,by in errors.items()},
 "mocap_duplicate_source_ids":sorted([int(f) for f in np.unique(ids) if np.sum(ids==f)>1 and 303<=f<=720]),
 "mocap_missing_source_ids":[int(f) for f in FRAMES if f not in row_for],
 "source_switches":switches,
 "right_wrist_quality_interval":"native through F427; quality-filled linear/SLERP from F428 onward, excluded",
 "mapping":"exact video_frame_index IDs; duplicates selected by smallest |video_time_offset_s|; only missing IDs are bracket-interpolated; frame mappings saved per row",
 "camera":"camera_mount_local_floor_1 exact RAS->mocap registration plus scene shift; head-camera corrections SLERP/linear-interpolated from same-source RAS keyframes; no full_ras_audit gauge",
 "R1_pad_conversion":"existing cb_svd_retarget.svd_gripper_pose(wrist, glove/MANO thumb index 4,8); widths are source fingertip-derived candidates, not validated R1 grasp limits",
 "handoff":"right source hand through F498, left from F499 after right wrist quality gap and source F509 left-contact evidence",
 "status":"diagnostic_only",
 "contact_caveat":"Hard source/side switches are diagnostic. Contact and replay require a separately verified continuous reference.",
 "hand_provenance_sha256":sha(RUN/"hand_provenance.npz"),
 "hashes":{"mocap":sha(MOC),"ef3r_joint_xyz_cam":sha(EF/"hands/joint_xyz_cam.npy"),"ef3r_joint_uv":sha(EF/"hands/joint_uv.npy"),"ras_raw":sha(REGDIR/"ras_raw.npz"),"registration":sha(REGDIR/"camera_mount_local_floor_1.json"),"baseline_targets":sha(PACKAGE/"paired_targets.npz"),"dense_pad_reference":sha(out)}}
(RUN/"retarget_diagnostic.json").write_text(json.dumps(audit,indent=2)+"\n")
print(json.dumps(audit,indent=2))
