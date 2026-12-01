import os,json,hashlib,sys
from pathlib import Path
import numpy as np
root=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
out=root/"examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/registered-diagnostic-20261112"
inp=out/"registered_inputs"; inp.mkdir(parents=True,exist_ok=True)
(out/"results").mkdir(exist_ok=True); (out/"demo").mkdir(exist_ok=True)
ef=Path("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven")
objp=ef/"object_instance.npz"; od=np.load(objp)
meta=Path("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/episode_meta/episode_000005/smplx/smplx_episode.npz")
X=np.load(ef/"camera/positions.npy")[303:579]; E=np.load(meta); Y=E["tracker_position"][303:579,0]
xm,ym=X.mean(0),Y.mean(0); U,s,Vt=np.linalg.svd((Y-ym).T@(X-xm)/len(X)); D=np.eye(3);D[-1,-1]=np.linalg.det(U@Vt); R=U@D@Vt
scale=float(np.sum(s*np.diag(D))/np.mean(np.sum((X-xm)**2,axis=1))); t=ym-scale*R@xm
pred=scale*X@R.T+t; err=np.linalg.norm(pred-Y,axis=1)
def pts(a): return scale*np.asarray(a)@R.T+t
arr={k:od[k].copy() for k in od.files}
for k in ("verts","obj_points","surface_pick_V","surface_place_V","center_pre","center_placed","support_placed","pca_center"):
 if k in arr and arr[k].shape[-1:]==(3,): arr[k]=pts(arr[k])
if "pca_axes" in arr: arr["pca_axes"]=R@arr["pca_axes"]
regobj=inp/"object_instance_registered.npz"; np.savez_compressed(regobj,**arr)
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest={"task":"EgoExplore ep5 physical registration diagnostic","source_episode":5,"source_window_seconds":[10.1,19.3],"source_frames":276,"fps":30,"registration":{"method":"camera-center Umeyama similarity, EF3R camera positions 303:579 to EgoExplorer tracker_position role=camera","scale":scale,"rotation_ef_to_mocap_y_up":R.tolist(),"translation_m":t.tolist(),"fit_rmse_m":float(np.sqrt(np.mean(err**2))),"heldout_p95_m":float(np.percentile(err,95)),"max_m":float(err.max()),"qualification":"diagnostic only; held-out camera residual exceeds metric-registration gate"},"assets":{"object_instance_source":str(objp),"object_instance_source_sha256":sha(objp),"registered_object_npz":str(regobj),"registered_object_sha256":sha(regobj),"target_npz":str(root/"examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/targets_full276.npz")},"physical_mode":"object_physics=True; no object pose following after handoff; no gravity_align file in isolated inputs, so transformed place surface remains release support"}
(out/"registration_manifest.json").write_text(json.dumps(manifest,indent=2))
print(json.dumps({"scale":scale,"rmse":manifest["registration"]["fit_rmse_m"],"p95":manifest["registration"]["heldout_p95_m"],"registered_npz":str(regobj)}))
sys.path.insert(0,str(root/"scripts/compat"))
import cb_large_range_sim as cb
cb.LR_RESULTS_DIR=str(out/"results"); cb.LR_DEMO_DIR=str(out/"demo")
cb.main(stride=1,ik_only=False,wbc=True,use_yaw=True,smooth=False,targets=str(root/"examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/targets_full276.npz"),name="ego_ep5_registered_camera_fit",object_npz=str(regobj),object_physics=True,grip_mode="states",clock_mode="source",legacy_physics=False)

