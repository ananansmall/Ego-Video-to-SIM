import cv2,json,sys
import numpy as np
import pickle
import torch
from pathlib import Path
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1)
st=Path("examples/egoexplore/ep4/runs")
native=st/"ep4-ras-05a6120-20261117-0954-stage3-recovery/ras"
d=pickle.loads((native/"_pre_dedup_masks.pkl").read_bytes())
P=torch.load("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt",map_location="cpu",weights_only=True)
z=np.asarray(P["depth_metric_global"]); cf=np.asarray(P["depth_confidence_global"]); K=np.asarray(P["intrinsics_K_global"]); E=np.asarray(P["camera_pose_metric_global"])
idx=np.asarray(P["depth_frame_indices"])
rw=d["world_points"]; rc=np.load(native/"recovery_cache/world_points_conf.npy")
frames=np.linspace(0,3108,41).astype(int)
video=cv2.VideoCapture(str(P["video_path"]))
sift=cv2.SIFT_create(nfeatures=1400)
bf=cv2.BFMatcher()
gf=lambda image:cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
anchor=[]
for j in (7,8,9,10,11):
 k=int(np.argmin(abs(idx-frames[j])))
 video.set(cv2.CAP_PROP_POS_FRAMES,int(idx[k])); ok,img=video.read()
 assert ok and P["depth_metric_valid_global"][k]
 eim=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),tuple(z.shape[:0:-1]))
 rimage=np.asarray(d["images_dict"][j])
 assert rimage.shape[:2]==rw[j].shape[:2]
 ekey,evec=sift.detectAndCompute(gf(eim),None)
 rkey,rvec=sift.detectAndCompute(gf(rimage),None)
 match=[m for m,n in bf.knnMatch(evec,rvec,k=2) if m.distance < .73*n.distance]
 pe=np.array([ekey[m.queryIdx].pt for m in match]); pr=np.array([rkey[m.trainIdx].pt for m in match])
 _, fmask=cv2.findFundamentalMat(pe,pr,cv2.USAC_MAGSAC,1.4,.999,10000)
 x,y=pe.round().astype(int).T; X,Y=pr.round().astype(int).T
 ec=cf[k,y,x]; rr=rc[j,Y,X]; uv=z[k,y,x]
 keep=(np.isfinite(uv)&(uv>.04)&(uv<10)&(rr>=3)&np.isfinite(ec)&(ec>=np.nanpercentile(cf[k],24))
       &np.all(np.isfinite(rw[j,Y,X]),axis=1)&(fmask.ravel()>0))
 ray=np.c_[pe[keep],np.ones(int(keep.sum()))]@np.linalg.inv(K[k]).T
 plane=ray*uv[keep,None]
 world=(plane-E[k,:3,3])@E[k,:3,:3]
 anchor.append((world,rw[j,Y[keep],X[keep]]))
 print(frames[j],idx[k], len(match),int(keep.sum()),flush=True)

def sim(x,y):
 a=x-x.mean(0); b=y-y.mean(0); U,D,V=np.linalg.svd(b.T@a)
 sgn=np.sign(np.linalg.det(U@V)); corr=np.diag([1,1,sgn]); R=U@corr@V
 s=float(sum(D*np.diag(corr))/np.sum(a*a))
 t=y.mean(0)-s*(R@x.mean(0))
 return s,R,t
def err(params,x,y):
 s,R,t=params
 return np.linalg.norm(s*x@R.T+t-y,axis=1)

rng=np.random.default_rng(321)
rows=[]
for held in (0,1,2,3,4):
 x,y=(np.concatenate(v) for v in zip(*(a for i,a in enumerate(anchor) if i!=held)))
 best=0; final=None
 for _ in range(3000):
  inx=rng.choice(len(x),5,replace=False)
  fit=sim(x[inx],y[inx]); score=err(fit,x,y)
  if (score<.03).sum() > best:
   best=int((score<.03).sum()); final=score<.03
 goal=sim(x[final],y[final])
 rows.append(dict(ras_source_frame=int(frames[7+held]),ef3r_depth_source_frame=int(idx[np.argmin(abs(idx-frames[7+held]))]),ras_per_ef3r_meter=float(goal[0]),fitting_inliers=best,fitting_pairs=len(x),test_pairs=len(anchor[held][0]),heldout_residual_ras_quantiles=np.quantile(err(goal,*anchor[held]),[.25,.5,.75,.95]).tolist(),heldout_equiv_ef_mm_p95=float(np.quantile(err(goal,*anchor[held]),.95)/goal[0]*1000),translation_ras=goal[2].tolist(),rotation_ef_to_ras=goal[1].tolist()))
 print("held",int(frames[7+held]),"scale",round(goal[0],5),"inliers",best,"of",len(x),"train",np.quantile(err(goal,x[final],y[final]),[.5,.95]).round(4),"heldout",np.quantile(err(goal,*anchor[held]),[.25,.5,.75,.95]).round(4),"t",goal[2].round(3),"R",np.round(Rotation.from_matrix(goal[1]).as_rotvec(),3),flush=True)

out=st/"ras-native-r1-20261117"/"registration"
out.mkdir(exist_ok=True)
result=dict(scope="Independent static scene check, leave one RAS view out. SIFT matches nearest EF3R depth anchors (may be different decoded source frames); residuals include depth noise and camera registration. Not accurate enough for source gripper retargeting.", quantiles=[.25,.5,.75,.95],rows=rows)
(out/"depth_correspondence_probe.json").write_text(json.dumps(result,indent=2)+"\n")

