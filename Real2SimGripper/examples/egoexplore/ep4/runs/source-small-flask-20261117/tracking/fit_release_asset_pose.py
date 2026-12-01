"""Project the known source asset onto a reviewed post-release frame on the same bench."""
from pathlib import Path
import json
import cv2,numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
import trimesh

r=Path("examples/egoexplore/ep4/runs/source-small-flask-20261117")
out=r/"tracking/release_seed"
d=np.load(out/"release_mask.npz",allow_pickle=False)
frame=int(d["source_frame"]); coarse=d["mask"].astype(bool)
img=cv2.imread(str(out/"frames/000000.jpg"))
v=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)[...,2]
rim=ndimage.binary_dilation(coarse,iterations=6)&~ndimage.binary_dilation(coarse)
mask=ndimage.binary_fill_holes(ndimage.binary_closing(coarse&(v>=np.quantile(v[rim],.84)+4),iterations=2))&coarse
label,n=ndimage.label(mask)
counts=np.bincount(label.ravel());counts[0]=0
mask=label==np.argmax(counts)
c=np.load(r/"camera/dense/camera_poses_ras.npz")
row=np.flatnonzero(c["source_frames"]==frame)
assert len(row)==1
C=c["w2c"][row[0]]; K=c["intrinsic"]
reg=np.load(r/"asset/registered/placed_asset.npz",allow_pickle=False)
T=reg["T_world_flask"].copy(); scale=float(reg["ras_units_per_meter"]); z=T[2,3]*scale
m=trimesh.load(r/"asset/registered/small_flask_textured_metric.glb",force="mesh",process=False)
V=np.asarray(m.vertices)*scale
Y,X=np.where(mask)
assert len(X)>100
def pix(points):
    p=(points@C[:3,:3].T+C[:3,3])@K.T
    return p[:,:2]/p[:,2:]
C0=-C[:3,:3].T@C[:3,3]
ray=C[:3,:3].T@np.linalg.solve(K,[np.median(X[Y>=np.quantile(Y,.92)]),max(Y),1.])
guess=(C0+(z-C0[2])*ray/ray[2])[:2]
expected=np.array([np.quantile(X,.025),np.quantile(Y,.025),np.quantile(X,.975),np.quantile(Y,.975)])
def err(xy):
    uv=pix(V[::3]+[xy[0],xy[1],z])
    return np.r_[np.quantile(uv,.02,axis=0),np.quantile(uv,.98,axis=0)]-expected
fit=least_squares(err,guess,bounds=(guess-.045,guess+.045))
T[:2,3]=fit.x/scale
uv=np.rint(pix(V+np.r_[fit.x,z])).astype(np.int32)
pred=np.zeros(mask.shape,np.uint8)
for tri in uv[m.faces]:
    cv2.fillConvexPoly(pred,tri,1)
iou=float(np.count_nonzero(mask&(pred>0))/np.count_nonzero(mask|(pred>0)))
for layer,color in [(mask,(30,255,90)),(pred,(250,145,35))]:
    contours,_=cv2.findContours(layer.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img,contours,-1,color,1)
cv2.imwrite(str(out/"release_asset_backprojection.png"),img)
np.savez_compressed(out/"release_asset_pose.npz",T_world_flask=T,source_frame=frame,ras_units_per_meter=scale,
                    silhouette_iou=iou)
s=dict(source_frame=frame,placed_xyz_m=T[:3,3].tolist(),silhouette_iou=iou,
       raw_prompt_pixels=int(coarse.sum()),desk_rejected_mask_pixels=int(mask.sum()),
       quality="single manually reviewed source anchor; initial orientation upright; same scene metric uncertainty")
(out/"release_asset_pose.json").write_text(json.dumps(s,indent=2)+"\n")
print(json.dumps(s,indent=2))

