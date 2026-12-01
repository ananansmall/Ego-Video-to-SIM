"""Run the native SAM3D renderer on a validated same-frame RGB mask and metric depth."""
import importlib.util
import json,os,sys
from pathlib import Path
import cv2,numpy as np
import torch

repo=Path.cwd()
native=repo/"examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene"
data_dir=Path(sys.argv[1]).resolve()
seed=json.loads((data_dir/"mask_metadata.json").read_text())
frame=int(seed["source_frame"])
ef=torch.load("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt",map_location="cpu",weights_only=True,mmap=True)
assert Path(seed["source_video"]).resolve()==Path(ef["video_path"]).resolve()
indexes=np.flatnonzero(np.asarray(ef["depth_frame_indices"])==frame)
assert len(indexes)==1 and bool(ef["depth_metric_valid_global"][indexes[0]])
i=int(indexes[0])
dep=np.asarray(ef["depth_metric_global"][i]); K=np.asarray(ef["intrinsics_K_global"][i])
out_h,out_w=dep.shape
with np.load(data_dir/"same_frame_mask.npz",allow_pickle=False) as f:
    mask=cv2.resize(f["mask"].astype(np.uint8),(out_w,out_h),interpolation=cv2.INTER_NEAREST)>0
img=cv2.cvtColor(cv2.resize(cv2.imread(str(data_dir/"input/000000.jpg")),(out_w,out_h)),cv2.COLOR_BGR2RGB)
yy,xx=np.indices(dep.shape)
pmap=(np.stack((xx,yy,np.ones_like(xx)),axis=-1)@np.linalg.inv(K).T)*dep[...,None]
assert mask.sum()>100 and np.isfinite(pmap[mask]).all()
cv2.imwrite(str(data_dir/"sam3d_metric_mask.png"),mask.astype(np.uint8)*255)
np.savez_compressed(data_dir/"metric_camera_input.npz",source_frame=frame,K=K,pointmap=pmap)
sys.path.insert(0,str(native))
os.chdir(native)
from src.instance_generation import generate_3d_asset
spec=importlib.util.spec_from_file_location("sam3d_notebook_inference",native/"sam-3d-objects/notebook/inference.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
inference=module.Inference(config_file="./models/SAM3D/checkpoints/pipeline.yaml",compile=False)
print(f"Starting native SAM3D on exact source frame {frame} with {mask.sum()} mask pixels",flush=True)
asset=generate_3d_asset(img,mask,pmap,np.eye(4),inference)
mesh=asset["original_mesh"]
mesh.export(data_dir/"small_flask_sam3d.glb")
pose=np.asarray(asset["T"])
np.save(data_dir/"sam3d_T_camera_from_asset.npy",pose)
(d:=data_dir/"sam3d_reconstruction.json").write_text(json.dumps(dict(source=seed["source_video"],source_frame=frame,
    mask_pixels=int(mask.sum()),native_shape_extent=mesh.extents.tolist(),native_mesh_bounds=mesh.bounds.tolist(),
    vertices=len(mesh.vertices),triangles=len(mesh.faces),pose_camera_from_asset=pose.tolist(),
    frame_alignment_status="same-frame RGB, local metric depth input, camera-to-world mount and glass scale checked separately"),indent=2)+"\n")
print(d,flush=True)

