from pathlib import Path
import json,shutil,hashlib
import numpy as np,cv2,trimesh
P=Path(__file__).resolve().parent
A=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/full_ras_audit")
F=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/actual-flask-sam3d-20261112")
raw=np.load(A/"ras_raw.npz"); ix=int(np.flatnonzero(raw["source_frames"]==509)[0]); w2c=raw["w2c"][ix]
reg=json.loads((A/"camera_mount_local_floor_1.json").read_text()); sm=float(reg["scale"]); Rm=np.asarray(reg["rotation"],float); tm=np.asarray(reg["translation"],float)
Rcr=w2c[:3,:3].T; Ccr=-Rcr@w2c[:3,3]; Cmetric=sm*(Rm@Ccr)+tm; Rcam_metric=Rm@Rcr
pose=json.loads((A/"F509_common_scale_pose_fit.json").read_text()); Tmetric=np.asarray(pose["metric_T_from_scaled_local"],float); scale_obj=float(pose["scale_m_per_unit"]); Robj=Tmetric[:3,:3]; tobj=Tmetric[:3,3]
Tcam=np.eye(4); Tcam[:3,:3]=Rcam_metric.T@Robj; Tcam[:3,3]=Rcam_metric.T@(tobj-Cmetric)
assert np.max(np.abs(Tcam[:3,:3].T@Tcam[:3,:3]-np.eye(3)))<1e-5
pose_dir=P/"object_pose_F509_common144"; (pose_dir/"ob_in_cam").mkdir(parents=True,exist_ok=True)
source_mesh=F/"flask_F509_sam3d_local.glb"; scene=trimesh.load(str(source_mesh),process=False); mesh=scene.dump(concatenate=True) if isinstance(scene,trimesh.Scene) else scene
mesh=mesh.copy(); mesh.vertices*=scale_obj; mesh.export(pose_dir/"scaled_mesh.obj"); np.savetxt(pose_dir/"ob_in_cam/000000.txt",Tcam,fmt="%.10f")
assert list(pose_dir.glob("*.mtl"))
K=raw["K_mean"]; proj=mesh.vertices@Tcam[:3,:3].T+Tcam[:3,3]; q=proj@K.T; uv=q[:,:2]/q[:,2,None]; hull=cv2.convexHull(np.round(uv[proj[:,2]>0]).astype(np.int32)); sil=np.zeros((368,720),np.uint8); cv2.fillConvexPoly(sil,hull,1); mask=np.load(F/"selected_flask_mask.npz")["mask"]>0; iou=float(np.logical_and(sil,mask).sum()/np.logical_or(sil,mask).sum()); assert abs(iou-pose["silhouette_iou"])<5e-3
source_hash=hashlib.sha256(source_mesh.read_bytes()).hexdigest()
meta={"source_frame_id":509,"ras_raw_row":ix,"pose_scope":pose["pose_scope"],"T_metric_from_scaled_local":Tmetric.tolist(),"T_camera_from_scaled_local":Tcam.tolist(),"object_scale_m_per_unit":scale_obj,"ras_to_metric_scale":sm,"registered_mesh_sha256":json.loads((F/"registered_flask_manifest.json").read_text())["asset_registered_sha256"],"local_mesh_sha256":source_hash,"independent_mask_hull_iou":iou,"visual_only":"This mesh and pose are for AGILE image-space optimization only; collider/physics remain unqualified."}
(pose_dir/"pose_manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
src=P/"agile_F509_left"/"seq"; dst=P/"agile_F509_common_left"/"seq"; assert not dst.exists(); shutil.copytree(src,dst,symlinks=True); (dst/"object_pose").unlink(); (dst/"object_pose").symlink_to(pose_dir.resolve(),target_is_directory=True)
(dst/"source_frame_map.json").write_text(json.dumps({"sequence_row":0,"source_video_frame_id":509,"ras_raw_row":ix,"hand_side":"left","mocap_row":509,"mocap_video_frame_index":509,"mocap_video_time_offset_s":float(np.load("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/smplx/smplx_episode.npz",allow_pickle=True)["video_time_offset_s"][509])},indent=2)+"\n")
print(json.dumps({"pose_dir":str(pose_dir),"seq":str(dst),"Tcam":Tcam.tolist(),"scale":scale_obj,"hull_iou":iou,"mesh_extents_m":mesh.extents.tolist()},indent=2))
