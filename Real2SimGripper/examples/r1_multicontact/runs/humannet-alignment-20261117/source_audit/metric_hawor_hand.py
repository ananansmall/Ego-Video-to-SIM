"""Register the same-ID HaWoR camera-space hand to the scene using aligned raw depth."""
from pathlib import Path
import json
import cv2
import numpy as np

SID="ZY20210800001_H1_C5_N15_S57_s03_T1"
source=Path("/cto_studio/linzhengan/dataset/hoi4d/extracted")/SID
cache=Path("/cto_studio/linzhengan/mano_ws/output/mano/_buff_hoi4d")/SID
here=Path(__file__).parent
pnp=np.load(here/"metric_camera_pnp.npz",allow_pickle=False)
K=pnp["K"]
support=json.loads((here/"metric_support.json").read_text())
T=np.asarray(support["nominal_T_floor_world_from_camera0"]) @ pnp["T_camera0_from_camera"]
obs=np.load(cache/"reconstruction/hawor_results_0_300.npz",allow_pickle=False)
xyz=np.load(cache/"tracks_0_300/model_joints.npy",allow_pickle=False)[1].astype(float)
assert xyz.shape==(300,21,3)
focal=float(obs["img_focal"])
center=np.array([960.,540.])
raw=obs["pred_valid"][1] & (xyz[:,0,2]>.1) & np.isfinite(xyz).all(axis=(1,2))
valid=np.zeros(300,bool)
depth=np.full(300,np.nan)
wrist_px=np.full((300,2),np.nan)
camera_hand=np.full_like(xyz,np.nan)
for i in np.flatnonzero(raw):
    key=xyz[i,0]
    pixel=key[:2]*focal/key[2]+center
    wrist_px[i]=pixel
    u,v=np.rint(pixel).astype(int)
    if u<0 or u>=1920 or v<0 or v>=1080:
        continue
    z=cv2.imread(str(source/"raw_depth"/f"{i:05}.png"),cv2.IMREAD_UNCHANGED)
    near=z[max(v-7,0):v+8,max(u-7,0):u+8]/1000.
    prior=key[2]*K[0,0]/focal
    candidates=near[(near>.3)&(np.abs(near-prior)<.16)]
    if len(candidates)<10:
        continue
    depth[i]=np.quantile(candidates,.35)
    metric_wrist=np.linalg.solve(K,np.r_[pixel,1.])*depth[i]
    camera_hand[i]=xyz[i]+metric_wrist-key
    valid[i]=True
world_hand=camera_hand@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3]
np.savez_compressed(here/"metric_hawor_hand.npz",source_frames=np.arange(300), valid=valid,
    joints_hawor_camera_m=xyz, joints_metric_camera_m=camera_hand, joints_fixture_world_m=world_hand,
    wrist_depth_measurement_m=depth, wrist_source_pixel=wrist_px, T_fixture_from_camera=T, K=K)
print("Same sequence indexed raw 3D hand rows", int(raw.sum()), "with raw depth",int(valid.sum()),
      "frames range",np.flatnonzero(valid)[[0,-1]].tolist())
