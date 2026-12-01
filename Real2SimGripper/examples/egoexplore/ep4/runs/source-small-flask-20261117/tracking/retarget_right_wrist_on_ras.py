"""Put EF3R camera-space right-hand observations into the localized RAS frame."""
import csv,json,sys
from pathlib import Path
import numpy as np
import torch
repo=Path.cwd()
root=repo/"examples/egoexplore/ep4/runs/source-small-flask-20261117"
sys.path.insert(0,str(repo/"examples/456483158-mobile-grasp/scene_agile"))
from build_paired_scene import svd_gripper_pose
from replay_paired_scene import rg
ef=torch.load("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt",map_location="cpu",weights_only=True,mmap=True)
run=root/"camera/dense"
cam=np.load(run/"camera_poses_ras.npz")
metric_scale=float(json.loads((root/"camera/support_depth_probe.json").read_text())["ras_per_ef3r_meter"])
ra_h,ra_w=cam["image_hw"]
ef_h,ef_w=ef["root_intrinsics"]["image_size_hw"]
fs=np.asarray(ef["source_frame_indices"])
clock=np.asarray(ef["timestamps_sec"])
idx=np.searchsorted(fs,cam["source_frames"])
assert np.array_equal(fs[idx],cam["source_frames"])
side=1
j=np.asarray(ef["hand_joint_xyz_metric_full"])[idx,side]
K_ef=np.asarray(ef["hand_projection_K_full"])[idx]
valid=np.asarray(ef["hand_metric_valid_full"])[idx,side]&np.asarray(ef["hand_projection_K_valid_full"])[idx]
filled=np.asarray(ef["hand_missing_fill_full"])[idx,side]
confidence=np.asarray(ef["joint_contact_logits"].float())[idx,side]
pix=j@K_ef.transpose(0,2,1)
with np.errstate(divide="ignore",invalid="ignore"):
    uv=(pix[...,:2]/pix[...,2:]+.5)*np.array([ra_w/ef_w,ra_h/ef_h])-.5
R_cam=cam["w2c"][:,:3,:3]; t_cam=cam["w2c"][:,:3,3]
p=(np.concatenate((uv,np.ones_like(uv[...,:1])),axis=-1)@np.linalg.inv(cam["intrinsic"]).T)*j[...,2:]
world=(p-t_cam[:,None,:]/metric_scale)@R_cam
valid&=np.isfinite(world).all(axis=(1,2))&np.all(j[...,2]>.05,axis=1)
pad=np.full((len(valid),4,4),np.nan)
grip=np.full(len(valid),np.nan)
for k in np.flatnonzero(valid):
    try:
        xyz,rot,g=svd_gripper_pose(world[k,0],world[k,4],world[k,8],"right")
        pad[k]=np.eye(4)
        pad[k,:3,:3]=rot
        pad[k,:3,3]=xyz+rg.PAD_FWD*rot[:,0]
        grip[k]=g
    except (ValueError,np.linalg.LinAlgError):
        valid[k]=False
dest=root/"tracking";dest.mkdir(exist_ok=True)
out=dest/"source_right_wrist_ras_metric.npz"
np.savez_compressed(out,source_frames=fs[idx],timestamp_s=clock[idx],valid=valid,filled=filled,
    world_joints=world,uv_px=uv,T_world_pad_retarget=pad,grip_retarget=grip,
    contact_logits=confidence,image_hw=cam["image_hw"],ras_units_per_meter=metric_scale)
with (dest/"source_right_wrist.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["source_frame","source_t_s","valid","filled","pad_x_m","pad_y_m","pad_z_m","wrist_u_px","wrist_v_px"])
    for k in range(len(idx)):
        w.writerow([fs[idx[k]],clock[idx[k]],int(valid[k]),int(filled[k]),*pad[k,:3,3],*uv[k,0]])
report=dict(source_video=str(ef["video_path"]),right_hand_slot=side,local_ras_camera_rows=len(valid),
            usable_right_hand_rows=int(valid.sum()),filled_valid_rows=int((valid&filled).sum()),
            unit="meter (EF3R metric depth/local tabletop scale)",
            scope="same-frame views; model-derived right-hand observations. No synthesized path or omitted-frame interpolation.")
(dest/"source_right_wrist_report.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))

