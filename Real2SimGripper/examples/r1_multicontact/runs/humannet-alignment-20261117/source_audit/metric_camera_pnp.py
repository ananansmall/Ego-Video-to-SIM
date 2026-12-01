"""Metric static-background camera registration for the HOI4D bottle source."""
from pathlib import Path
import json
import cv2
import numpy as np

DATA=Path("/cto_studio/linzhengan/dataset/hoi4d/extracted/ZY20210800001_H1_C5_N15_S57_s03_T1")
OUT=Path(__file__).resolve().parent
cv2.setNumThreads(2)
focal=json.loads((DATA/"camera/recon/split_0/info.json").read_text())["orig_intrinsic"]
K=np.array([[focal["fx"],0,focal["cx"]],[0,focal["fy"],focal["cy"]],[0,0,1.]])
half=K.copy()
half[:2]*=.5
half[:2,2]-=.25
sift=cv2.SIFT_create(nfeatures=2300)
matcher=cv2.BFMatcher()

def detect(row):
    im=cv2.imread(str(DATA/"images"/f"{row:05d}.png"),cv2.IMREAD_GRAYSCALE)
    im=cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
    mask=np.full(im.shape,255,np.uint8)
    mask[230:,350:637]=0
    pts,f=sift.detectAndCompute(im,mask)
    return np.array([p.pt for p in pts]),f

p0,f0=detect(0)
original=(p0+.5)*2-.5
uv=np.rint(original).astype(int)
depth0=cv2.imread(str(DATA/"raw_depth/00000.png"),-1)[uv[:,1],uv[:,0]]*.001
valid=(depth0>.45)&(depth0<2.5)
d=depth0[valid]
world=(np.column_stack((original[valid],np.ones(len(d))))@np.linalg.inv(K).T)*d[:,None]
f0=f0[valid]
poses=np.full((300,4,4),np.nan)
counts=np.zeros(300,int)
med=np.full(300,np.nan)
poses[0]=np.eye(4)
counts[0]=len(d)
med[0]=0.
for row in range(1,300):
    p,f=detect(row)
    matches=[a for a,b in matcher.knnMatch(f0,f,k=2) if a.distance<.71*b.distance]
    src=np.array([world[a.queryIdx] for a in matches]).reshape(-1,3)
    dst=np.array([p[a.trainIdx] for a in matches]).reshape(-1,2)
    if len(src)<16:
        continue
    ok,r,t,inliers=cv2.solvePnPRansac(src,dst,half,None,iterationsCount=250,
        reprojectionError=2.0,confidence=.998,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or len(inliers)<16:
        continue
    idx=inliers.ravel()
    r,t=cv2.solvePnPRefineLM(src[idx],dst[idx],half,None,r,t)
    pixel=cv2.projectPoints(src[idx],r,t,half,None)[0].reshape(-1,2)
    med[row]=np.median(np.linalg.norm(pixel-dst[idx],axis=1))*2
    counts[row]=len(idx)
    ext=np.eye(4)
    ext[:3,:3]=cv2.Rodrigues(r)[0]
    ext[:3,3]=t[:,0]
    poses[row]=np.linalg.inv(ext)
valid=np.isfinite(poses).all(axis=(1,2))
np.savez_compressed(OUT/"metric_camera_pnp.npz", source_frames=np.arange(300),K=K,
    T_camera0_from_camera=poses, matched_inliers=counts, median_reprojection_px=med, valid=valid)
print("valid",int(valid.sum()),"inliers p05",np.quantile(counts[valid],.05),
      "median px p95",np.quantile(med[valid],.95),
      "camera displacement max m",np.max(np.linalg.norm(poses[valid,:3,3],axis=1)),flush=True)
