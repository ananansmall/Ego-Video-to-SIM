import os, cv2, json, hashlib, sys
import numpy as np
out=sys.argv[1]
src="/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4"
run="/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven"
valid=np.load(f"{run}/hands/valid.npy")
ids=np.arange(0,1095,3)
ids=ids[valid[ids].all(axis=1)]
assert len(ids)>0 and ids.min()>=0 and ids.max()<1095
cap=cv2.VideoCapture(src)
assert cap.isOpened(), "video open failed"
fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
assert n==1095 and (w,h)==(1920,970), (n,w,h)
existing={int(os.path.basename(p)[:5]) for p in __import__("glob").glob(f"{out}/seq/rgb/*.jpg")}
want=set(map(int,ids)); got=[]; i=0
while True:
 ok,frame=cap.read()
 if not ok: break
 if i in want:
  row=int(np.searchsorted(ids,i))
  if row not in existing:
   p=f"{out}/seq/rgb/{row:05d}.jpg"
   assert cv2.imwrite(p,frame,[cv2.IMWRITE_JPEG_QUALITY,95]), p
  got.append(i)
 i+=1
cap.release()
assert i==1095 and np.array_equal(got,ids), (i,len(got),len(ids))
K=np.load(f"{run}/camera/K_full.npy").astype(float)
K[:,0,:]*=w/512.0; K[:,1,:]*=h/256.0
Km=K[ids].mean(axis=0)
os.makedirs(f"{out}/seq/moge",exist_ok=True); np.savetxt(f"{out}/seq/moge/cam_K.txt",Km,fmt="%.9f")
import torch
ck=torch.load(f"{run}/inference_output.pt",map_location="cpu",weights_only=False)
v=ck["hand_vertex_xyz_metric_full"].float().numpy()[ids]
j=np.load(f"{run}/hands/joint_xyz_cam.npy")[ids]
for s in (0,1):
 d=f"{out}/ef3r_subset/slot{s}/hands"; os.makedirs(d,exist_ok=True)
 np.save(f"{d}/vertex_xyz_cam.npy",v[:,s:s+1].astype(np.float32))
 np.save(f"{d}/joint_xyz_cam.npy",j[:,s:s+1].astype(np.float32))
 np.save(f"{d}/valid.npy",np.ones((len(ids),1),bool))
manifest={"source_video":src,"source_sha256":hashlib.sha256(open(src,"rb").read()).hexdigest(),"source_frames":n,"source_fps":fps,"source_size_wh":[w,h],"ef3r_run":run,"ef3r_source_frames":1095,"ef3r_fps":29.97002997002997,"sample_stride_source_frames":3,"exact_source_frame_ids":ids.tolist(),"ef3r_timestamps_sec":np.load(f"{run}/camera/timestamps_sec.npy")[ids].tolist(),"both_hands_valid_source_frames":ids.tolist(),"hand_slot_semantics":{"0":"left","1":"right"},"intrinsics_policy":"mean of EF3R camera/K_full over exact selected source IDs, scaled from 512x256 model canvas to source pixels; AGILE mean-K contract","K_mean_source_pixels":Km.tolist(),"selected_count":len(ids),"rgb_count":len(got),"old_agile_seq_reused":False,"mocap_note":"Use LeRobot episode_000005/smplx_episode.npz video_frame_index mapping; never equate raw mocap rows with source IDs."}
with open(f"{out}/manifest.json","w") as f: json.dump(manifest,f,indent=2)
print(json.dumps({"out":out,"fps":fps,"source_frames":n,"sample_count":len(ids),"first_last":[int(ids[0]),int(ids[-1])],"contact_ids":[int(i) for i in ids if 390<=i<=620],"K_mean":Km.tolist()},indent=2))
