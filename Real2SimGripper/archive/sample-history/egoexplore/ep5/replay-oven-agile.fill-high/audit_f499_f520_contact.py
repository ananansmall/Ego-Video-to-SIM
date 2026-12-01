from pathlib import Path
import json,hashlib,csv
import numpy as np, cv2, trimesh
from scipy.spatial import cKDTree
EP=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5')
RUN=EP/'replay-oven-agile.fill-high';AS=EP/'agile-ep5-preflight.BmuXlp/contact_windows/ras_anchors'
OBJ=AS/'object_pose_F509_common144';SEQ=AS/'agile_F509_common_left/seq';AG=AS/'agile_F509_common_left/opt_result/aligned'
MOC=Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/smplx/smplx_episode.npz')
EF=Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=np.load(MOC); prov=np.load(RUN/'hand_provenance.npz'); efxyz=np.load(EF/'hands/joint_xyz_cam.npy');efvalid=np.load(EF/'hands/valid.npy')
ids=m['video_frame_index'].astype(int);offset=m['video_time_offset_s'];byf={int(f):np.flatnonzero(ids==f) for f in np.unique(ids)}
pidx={int(f):i for i,f in enumerate(prov['source_frame'])};rows=[]
for f in range(498,522):
 i=pidx[f];rs=byf.get(f,np.array([],int));row=None;offs=None;touch=None
 if len(rs):
  row=int(rs[np.argmin(np.abs(offset[rs]))]);offs=float(offset[row]);touch=[int(m['tactile_L_L4_contact'][row].sum()),int(m['tactile_R_L4_contact'][row].sum())]
 rows.append({'frame':f,'mocap_rows':rs.tolist(),'selected_mocap_row':row,'time_offset_s':offs,'tactile_l4_LR':touch,'accepted_h_LR':prov['accepted_anchor_count'][i].astype(int).tolist(),'raw_anchor_valid_LR':prov['raw_anchor_valid_count'][i].astype(int).tolist(),'fill_LR':prov['missing_fill'][i].astype(bool).tolist(),'metric_valid_LR':prov['metric_valid'][i].astype(bool).tolist(),'accepted_bracket_LR':{'previous_or_exact':prov['previous_or_exact_accepted_frame'][i].astype(int).tolist(),'next':prov['next_accepted_frame'][i].astype(int).tolist()}})
mesh=trimesh.load(str(OBJ/'scaled_mesh.obj'),process=False);V=np.asarray(mesh.vertices)
T0=np.loadtxt(OBJ/'ob_in_cam/000000.txt')
with np.load(AG/'object_poses.npz') as z:T1=z['object_poses_in_cam'][0];scaleopt=float(z['object_scale'])
mask=cv2.imread(str(SEQ/'mask/object/00000.png'),cv2.IMREAD_GRAYSCALE)>0;H,W=mask.shape;K=np.loadtxt(SEQ/'moge/cam_K.txt')
def hull_iou(T):
 X=V@T[:3,:3].T+T[:3,3];good=X[:,2]>1e-6;proj=X[good]@K.T;uv=proj[:,:2]/proj[:,2,None];h=cv2.convexHull(np.round(uv).astype(np.int32));pred=np.zeros((H,W),np.uint8);cv2.fillConvexPoly(pred,h,1);return float((pred.astype(bool)&mask).sum()/(pred.astype(bool)|mask).sum())
pre_iou=hull_iou(T0);post_iou=hull_iou(T1)
tree=cKDTree(V@T0[:3,:3].T+T0[:3,3]);hand=[]
prov_idx=pidx[509]
for slot,side in [(0,'left'),(1,'right')]:
 d=tree.query(efxyz[509,slot].astype(float))[0]*1000
 hand.append({'side':side,'ef3r_valid':bool(efvalid[509,slot]),'accepted_h_anchor_count':int(prov['accepted_anchor_count'][prov_idx,slot]),'filled':bool(prov['missing_fill'][prov_idx,slot]),'nearest_mesh_vertex_mm':{'min':float(d.min()),'p05':float(np.quantile(d,.05)),'median':float(np.median(d)),'wrist_joint0':float(d[0]),'thumb_tip_joint4':float(d[4]),'index_tip_joint8':float(d[8])}})
rr=np.flatnonzero(ids==509);row=int(rr[np.argmin(np.abs(offset[rr]))]);
times={'video_fps':29.97002997002997,'source_frame_509_time_s':509/29.97002997002997,'ef3r_time_s':float(np.load(EF/'camera/timestamps_sec.npy')[509]),'mocap_selected_row':row,'mocap_video_frame_index':int(ids[row]),'mocap_video_time_offset_s':float(offset[row]),'ras_source_frame_509_row':20}
csvp=RUN/'f499_f520_tactile_provenance.csv'
with csvp.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
prior_contact=json.load(open(AS/'f509_contact_geometry_preflight.json'))
handoff=RUN/'place_anchor/handoff_object_pose_candidates.json';handoff_json=json.load(open(handoff)) if handoff.exists() else None
inputs={'provenance':RUN/'hand_provenance.npz','mocap':MOC,'ef3r_xyz':EF/'hands/joint_xyz_cam.npy','ef3r_valid':EF/'hands/valid.npy','object_mesh':OBJ/'scaled_mesh.obj','object_pose':OBJ/'ob_in_cam/000000.txt','object_mask':SEQ/'mask/object/00000.png','rgb':SEQ/'rgb/00000.png','pre_agile_pose':OBJ/'ob_in_cam/000000.txt','post_agile_pose':AG/'object_poses.npz','f509_preflight':AS/'f509_contact_geometry_preflight.json'}
out={'scope':'F499-F520 source-contact/provenance gate. F509 geometry comparisons use the same exact source camera (720x368) and the fixed-scale F509 pre-AGILE object pose; camera-world gauge is not combined with V2 local-floor scene. No target package/AGILE/full replay is generated.','frames':rows,'F509_camera_contact_diagnostic':{'source_object_frame':509,'object_scale_m_per_local_unit':float(json.load(open(OBJ/'pose_manifest.json'))['object_scale_m_per_unit']),'pre_agile_hull_iou':pre_iou,'prior_agile_hull_iou':post_iou,'object_pose_translation_m_before':T0[:3,3].tolist(),'object_pose_translation_m_after':T1[:3,3].tolist(),'object_pose_translation_delta_mm':float(np.linalg.norm(T1[:3,3]-T0[:3,3])*1000),'object_scale_optimizer':scaleopt,'EF3R_same_camera_points_to_nearest_mesh_vertex':hand,'preflight_tactile_and_surface_audit':prior_contact,'pose_scope':'source-frame F509 only; camera-relative visual pose; asset collision remains unqualified'},'timestamps':times,'same_gauge_sparse_RAS_pose_candidates':handoff_json,'gates':{'left_499_520_has_accepted_H_anchors':False,'right_499_520_has_contact_supported_anchor':False,'same_hand_contact_pose_and_touch_agree':False,'native_agile_f509_preserves_source_mask_fit':bool(post_iou>=pre_iou),'common_object_frame_carry_supported_through_window':False},'blocked_reasons':['left has no accepted H hand anchor over F499-520 despite tactile L4 contact; its EF3R poses are filled','right accepted H anchors at selected frames but right tactile is zero through F514 and low thereafter; F509 EF3R right hand is >34mm from nearest mesh vertex at thumb and carries no tactile','F509 source camera-only bottle pose has fixed-scale hull IoU 0.818 before AGILE and 0.774 after the prior native AGILE run; the optimizer result is not accepted','sparse bottle pose fits at F499/F508/F518 are not dense motion truth and show substantial anchor-to-anchor displacement'], 'no_full_ras_to_local_scene_blend':True,'input_sha256':{k:sha(v) for k,v in inputs.items() if Path(v).is_file()}}
(RUN/'f499_f520_contact_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'timestamps':times,'F509_camera_contact_diagnostic':out['F509_camera_contact_diagnostic'],'gates':out['gates'],'blocked_reasons':out['blocked_reasons'],'input_sha256':out['input_sha256']},indent=2))