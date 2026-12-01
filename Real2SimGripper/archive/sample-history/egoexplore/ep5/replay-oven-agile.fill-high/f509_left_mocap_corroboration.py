#!/usr/bin/env python3
import json,hashlib
from pathlib import Path
import numpy as np, cv2, trimesh
from scipy.spatial import cKDTree
EP=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5')
RUN=EP/'replay-oven-agile.fill-high'; REG=EP/'registration-keyframes.ruwkkg2l'; FULL=REG/'full_ras_audit'
AS=EP/'agile-ep5-preflight.BmuXlp/contact_windows/ras_anchors'; OBJ=AS/'object_pose_F509_common144'; SEQ=AS/'agile_F509_common_left/seq'
MOC=Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/smplx/smplx_episode.npz')
EF=Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=np.load(MOC);frame=509;row=509
assert int(m['video_frame_index'][row])==frame
roles=list(m['tracker_roles']);li=roles.index('left_wrist')
reg=json.loads((FULL/'camera_mount_local_floor_1.json').read_text())
ras=np.load(FULL/'ras_raw.npz');ri=int(np.flatnonzero(ras['source_frames']==frame)[0]);w=ras['w2c'][ri]
Rc=w[:3,:3].T;Cc=-Rc@w[:3,3];Rmap=np.asarray(reg['rotation']);tmap=np.asarray(reg['translation']);scale=float(reg['scale'])
Rcw=Rmap@Rc;Cw=scale*(Rmap@Cc)+tmap
# Canonical mocap -> Z-up metric world, before V2 scene_shift.
SIM=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
origin=np.array([0.,0.,-float(m['ground_y_m'])])
glove_R=np.array([[.0717,.1236,-.9897],[-.133,.9846,.1133],[.9885,.1235,.087]])
attp=np.asarray(m['attachment_position'])[li];attR=np.asarray(m['attachment_rotation'])[li]
pt=np.asarray(m['tracker_position'][row,li],float);Rt=np.asarray(m['tracker_rotation'][row,li],float)
Rj=Rt@attR.T;Pj=pt-Rj@attp
gp=np.asarray(m['glove_left_points'][row],float);Jm=Pj+np.einsum('ij,kj->ki',Rj@glove_R,gp)
Jw=(SIM@Jm.T).T+origin;Jc=(Rcw.T@(Jw-Cw).T).T
mesh=trimesh.load(str(OBJ/'scaled_mesh.obj'),process=False);V=np.asarray(mesh.vertices)
pm=json.loads((OBJ/'pose_manifest.json').read_text());Tmetric=np.asarray(pm['T_metric_from_scaled_local'])
Vw=V@Tmetric[:3,:3].T+Tmetric[:3,3];Vc=(Rcw.T@(Vw-Cw).T).T
Tcam=np.loadtxt(OBJ/'ob_in_cam/000000.txt');cam_mesh=V@Tcam[:3,:3].T+Tcam[:3,3]
assert np.max(np.abs(cam_mesh-Vc))<1e-7
dist=cKDTree(Vc).query(Jc)[0]*1000
K=np.asarray(ras['K_mean'],float);q=Jc@K.T;uv=q[:,:2]/q[:,2,None]
rgb=np.asarray(ras['rgb'][ri]).copy();assert rgb.shape[:2]==(368,720)
mask=cv2.imread(str(SEQ/'mask/hand/00000.png'),cv2.IMREAD_GRAYSCALE)>0
dt=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5)
inside=[];maskdist=[]
for x,y in uv:
 xi,yi=int(round(x)),int(round(y));ok=(0<=xi<720 and 0<=yi<368)
 inside.append(bool(ok and mask[yi,xi]));maskdist.append(float(dt[yi,xi]) if ok else None)
vis=rgb.copy();contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(vis,contours,-1,(255,0,255),1)
for idx,(x,y) in enumerate(np.round(uv).astype(int)):
 if 0<=x<720 and 0<=y<368:
  color=(0,255,255) if idx==0 else ((0,0,255) if idx==4 else ((0,255,0) if idx==8 else (255,255,0)))
  cv2.circle(vis,(x,y),4,color,-1);cv2.putText(vis,str(idx),(x+3,y-3),cv2.FONT_HERSHEY_SIMPLEX,.28,color,1,cv2.LINE_AA)
overlay=RUN/'f509_left_mocap_on_source_rgb.png';cv2.imwrite(str(overlay),cv2.cvtColor(vis,cv2.COLOR_RGB2BGR))
quality=json.loads((Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/quality/quality.json')).read_text())
prov=np.load(RUN/'hand_provenance.npz');pi=int(np.flatnonzero(prov['source_frame']==frame)[0])
posecam=np.loadtxt(OBJ/'ob_in_cam/000000.txt');
out={'scope':'F509 corroboration only. Full-RAS metric map places the F509 bottle pose into canonical mocap gauge before scene shift; exact full-RAS w2c brings both into the same source camera. No mixing with V2 local-floor scene coordinates and no R1 target claim.','frame':frame,'video_time_sec':frame/29.97002997002997,'ef3r_timestamp_sec':float(np.load(EF/'camera/timestamps_sec.npy')[frame]),'mocap_row':row,'mocap_video_frame_index':int(m['video_frame_index'][row]),'mocap_video_time_offset_sec':float(m['video_time_offset_s'][row]),'mocap_tracker_quality_left_wrist':quality['tracker_interpolation']['left_wrist'],'ras_exact_source_row':ri,'source_camera_match_px':json.load(open(AS/'seq_stage2/input_manifest.json'))['rgb_source_match_error_px']['509'],'source_image_uv_points_wrist_thumb_index':uv[[0,4,8]].tolist(),'source_rgb_array_sha256':hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(),'object_scale_m_per_unit':float(pm['object_scale_m_per_unit']),'object_pose_camera_translation_m':posecam[:3,3].tolist(),'object_pose_world_metric_gauge':Tmetric.tolist(),'camera_pose_world_metric_gauge':{'R':Rcw.tolist(),'C':Cw.tolist()},'left_glove_world_joints_mocap_gauge':Jw.tolist(),'left_glove_camera_joints_m':Jc.tolist(),'left_glove_point_to_object_mesh_nearest_vertex_mm':{'min':float(dist.min()),'p05':float(np.quantile(dist,.05)),'median':float(np.median(dist)),'wrist':float(dist[0]),'thumb_tip':float(dist[4]),'index_tip':float(dist[8])},'left_glove_reprojection_to_agile_hand_mask':{'points_inside':int(sum(inside)),'point_count':21,'outside_distance_median_px':float(np.median([x for x in maskdist if x is not None])),'outside_distance_p95_px':float(np.quantile([x for x in maskdist if x is not None],.95)),'wrist_inside':inside[0],'thumb_tip_inside':inside[4],'index_tip_inside':inside[8],'mask_provenance':'AGILE input mask/hand/00000.png from seq_stage2_mano_left_stage2; metadata labels it EgoFound3R slot 0, frame 509, 2-frame sequence, marker residual mean 10.63mm/max 11.60mm; treat as model/preprocessing mask, not ground-truth segmentation.'},'F509_h_anchor_provenance':{'left_accepted':int(prov['accepted_anchor_count'][pi,0]),'left_fill':bool(prov['missing_fill'][pi,0]),'right_accepted':int(prov['accepted_anchor_count'][pi,1]),'right_fill':bool(prov['missing_fill'][pi,1])},'interpretation':'Mocap left hand has native tracker quality and tactile but its glove-derived 3D points project far outside the AGILE model hand mask and are at least 60.8mm from nearest bottle vertices. This disagrees with the filled EF3R left estimate. Keep both as a provenance disagreement; neither alone is accepted as a robot pad/grasp target.','hashes':{'mocap':sha(MOC),'full_ras_raw':sha(FULL/'ras_raw.npz'),'full_ras_registration':sha(FULL/'camera_mount_local_floor_1.json'),'object_pose_manifest':sha(OBJ/'pose_manifest.json'),'object_mesh':sha(OBJ/'scaled_mesh.obj'),'agile_hand_mask':sha(SEQ/'mask/hand/00000.png'),'source_rgb_frame_file':sha(FULL/'ras_raw.npz')}}
(RUN/'f509_left_mocap_corroboration.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))