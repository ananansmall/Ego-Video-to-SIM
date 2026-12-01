from pathlib import Path
import json, hashlib, shutil, os
import numpy as np, cv2, trimesh
P=Path(__file__).resolve().parent
PRE=P.parents[2]
RAS=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/full_ras_audit/ras_raw.npz")
REG=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/full_ras_audit/camera_mount_local_floor_1.json")
ASSET=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/actual-flask-sam3d-20261112")
SOURCE_MESH=ASSET/"flask_F509_sam3d_local.glb"
ASSET_MANIFEST=ASSET/"registered_flask_manifest.json"
manifest=json.loads(ASSET_MANIFEST.read_text())
assert manifest["source_frame"]==509 and manifest["collision_status"]=="not yet qualified; keep separate rim-corrected convex collider and run free-body + grasp tests"
raw=np.load(RAS); ix=int(np.flatnonzero(raw["source_frames"]==509)[0]); w2c=raw["w2c"][ix]
reg=json.loads(REG.read_text()); scale_map=float(reg["scale"]); Rmap=np.asarray(reg["rotation"],float); tmap=np.asarray(reg["translation"],float)
Rcr=w2c[:3,:3].T; Ccr=-Rcr@w2c[:3,3]
Cmetric=scale_map*(Rmap@Ccr)+tmap; Rcam_metric=Rmap@Rcr
Tlocal_metric=np.asarray(manifest["T_local_to_metric"],float); scale_obj=float(manifest["fitted_metric_local_scale_m_per_unit"])
Robj_metric=Tlocal_metric[:3,:3]/scale_obj; Tcam_obj=np.eye(4); Tcam_obj[:3,:3]=Rcam_metric.T@Robj_metric; Tcam_obj[:3,3]=Rcam_metric.T@(Tlocal_metric[:3,3]-Cmetric)
assert np.allclose(Tcam_obj[:3,:3].T@Tcam_obj[:3,:3],np.eye(3),atol=2e-5)
assert np.linalg.det(Tcam_obj[:3,:3])>0.999
pose_dir=P/"object_pose_F509"; (pose_dir/"ob_in_cam").mkdir(parents=True,exist_ok=True)
scene=trimesh.load(str(SOURCE_MESH),process=False)
mesh=scene.dump(concatenate=True) if isinstance(scene,trimesh.Scene) else scene
assert len(mesh.faces)==manifest["local_mesh_faces"] and getattr(mesh.visual,"uv",None) is not None
mesh=mesh.copy(); mesh.vertices*=scale_obj
mesh.export(pose_dir/"scaled_mesh.obj")
assert list(pose_dir.glob("*.mtl")), "OBJ material not exported"
np.savetxt(pose_dir/"ob_in_cam/000000.txt",Tcam_obj,fmt="%.10f")
# Confirm the transform maps back to the exact F509 Stage2 camera and reproduces the registered mask-hull result.
Tlr=np.asarray(manifest["ras_native_T_local_to_ras"],float)
Sim=np.eye(4); Sim[:3,:3]=scale_map*Rmap; Sim[:3,3]=tmap
assert np.max(np.abs(Sim@Tlr-Tlocal_metric))<1e-7
K=raw["K_mean"]; local=np.asarray(mesh.vertices)/scale_obj; Vcam=(local*scale_obj)@Tcam_obj[:3,:3].T+Tcam_obj[:3,3]
proj=Vcam@K.T; uv=proj[:,:2]/proj[:,2,None]; hull=cv2.convexHull(np.round(uv[Vcam[:,2]>0]).astype(np.int32)); sil=np.zeros(raw["depth"].shape[1:],np.uint8); cv2.fillConvexPoly(sil,hull,1)
mask=np.load(ASSET/"selected_flask_mask.npz")["mask"]>0
hull_iou=float(np.logical_and(sil,mask).sum()/np.logical_or(sil,mask).sum())
assert abs(hull_iou-manifest["independent_f509_camera_projected_convex_hull_mask_iou"])<1e-6
for hand in ("left","right"):
 src=P/f"seq_stage2_mano_{hand}_stage2"; dst=P/f"agile_F509_{hand}"/"seq"
 for sub in ("rgb","moge/depth","moge/valid_mask","mask/hand","mask/object","wilor","hand_processed"):
  (dst/sub).mkdir(parents=True,exist_ok=True)
 shutil.copy2(src/"rgb/00000.png",dst/"rgb/00000.png")
 shutil.copy2(src/"moge/cam_K.txt",dst/"moge/cam_K.txt")
 for sub in ("depth","valid_mask"):
  shutil.copy2(src/f"moge/{sub}/00000.png",dst/f"moge/{sub}/00000.png")
 for sub in ("hand","object"):
  shutil.copy2(src/f"mask/{sub}/00000.png",dst/f"mask/{sub}/00000.png")
 for f in (src/"wilor").glob("*.npz"):
  with np.load(f,allow_pickle=True) as z:
   arrays={k:(z[k][:1] if z[k].ndim>0 and z[k].shape[0]==2 else z[k]) for k in z.files}
  np.savez_compressed(dst/"wilor"/f.name,**arrays)
 for f in (src/"hand_processed").glob("*.npz"):
  with np.load(f,allow_pickle=True) as z:
   arrays={}
   for k in z.files:
    a=z[k]
    arrays[k]=(a[:1] if a.ndim>0 and a.shape[0]==2 else a)
  np.savez_compressed(dst/"hand_processed"/f.name,**arrays)
 (dst/"object_pose").symlink_to(pose_dir.resolve(),target_is_directory=True)
 source_map={"sequence_row":0,"source_frame_id":509,"ef3r_timestamp_sec":float(np.load("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven/camera/timestamps_sec.npy")[509]),"ras_raw_row":ix,"ras_source_frame_id":509,"hand_slot":0 if hand=="left" else 1,"hand_side":hand}
 (dst/"source_frame_map.json").write_text(json.dumps(source_map,indent=2)+"\n")
record={"source_frame_id":509,"ras_raw_row":ix,"stage2_w2c_source_frame_id":509,"T_local_to_metric":Tlocal_metric.tolist(),"T_camera_object_metric":Tcam_obj.tolist(),"object_scale_m_per_local_unit":scale_obj,"ras_to_metric":{"scale":scale_map,"rotation":Rmap.tolist(),"translation":tmap.tolist()},"hull_iou_f509":hull_iou,"source_mesh":str(SOURCE_MESH),"source_mesh_sha256":hashlib.sha256(SOURCE_MESH.read_bytes()).hexdigest(),"asset_manifest":str(ASSET_MANIFEST),"registered_asset_sha256":manifest["asset_registered_sha256"],"camera_pose_conversion":"RAS w2c -> c2w; map camera center/orientation through registered room-to-mocap similarity; compute rigid camera-relative object pose. Mesh metric scale is baked into scaled_mesh.obj.","visual_only_note":"The source manifest explicitly leaves collision unqualified; AGILE is a visual optimizer, not a physics/collider acceptance test."}
(pose_dir/"pose_manifest.json").write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps({"pose_dir":str(pose_dir),"T_camera_object":Tcam_obj.tolist(),"scale":scale_obj,"hull_iou":hull_iou,"mesh_mtl":str(list(pose_dir.glob("*.mtl"))[0]),"seq_paths":[str(P/f"agile_F509_{h}/seq") for h in ("left","right")]},indent=2))
