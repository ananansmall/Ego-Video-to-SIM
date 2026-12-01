"""Place a same-frame SAM3D asset on the calibrated source support and reproject."""
import json
from pathlib import Path
import cv2,numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

root=Path("examples/egoexplore/ep4/runs/source-small-flask-20261117")
seed=root/"asset/depth_seed_530"
camera=root/"camera"
out=root/"asset/registered"
out.mkdir(parents=True,exist_ok=True)
plan=json.loads((camera/"flask_foot_support_probe.json").read_text())
scale=float(json.loads((camera/"support_depth_probe.json").read_text())["ras_per_ef3r_meter"])
mask_file=np.load(seed/"same_frame_mask.npz",allow_pickle=False)
f=int(mask_file["source_frame"]); mask=mask_file["mask"]
mask_other=np.load(root/"masks/sam3_box_seed/seed_masks.npz",allow_pickle=False)["out_binary_masks"][0].astype(bool)
cams=np.load(camera/"dense/camera_poses_ras.npz",allow_pickle=False)
poses={int(k):v for k,v in zip(cams["source_frames"],cams["w2c"])}
K=cams["intrinsic"]; h,w=mask.shape
P=poses[f]; C=P[:3,:3].T
mesh=trimesh.load(seed/"small_flask_sam3d.glb",force="mesh",process=False)
T=np.load(seed/"sam3d_T_camera_from_asset.npy")
sv=float(np.cbrt(abs(np.linalg.det(T[:3,:3]))))
R=C@T[:3,:3]/sv
axis=R[:,1]
vertical=np.array([0.,0.,np.sign(axis[2])])
rot,_=Rotation.align_vectors(vertical[None],axis[None])
world_rot=rot.as_matrix()@R
V=np.asarray(mesh.vertices)@world_rot.T
base_center=V.mean(0)
base_center[2]=V[:,2].min()
V-=base_center
z=float(plan["median_local_plane_z"])

def project(V, pose):
    X=V@pose[:3,:3].T+pose[:3,3]
    x=X@K.T
    return x[:,:2]/x[:,2:]

yy,xx=np.where(mask)
observed=np.array([np.quantile(xx,.02),np.quantile(yy,.025),np.quantile(xx,.98),np.quantile(yy,.975)])
def residual(p):
    xyz=V[::3]*(scale*sv*p[2])+[p[0],p[1],z]
    uv=project(xyz,P)
    model=np.r_[np.quantile(uv,.02,axis=0),np.quantile(uv,.98,axis=0)]
    return np.r_[model-observed,(p[2]-1)*18.]

xy=np.asarray(plan["projected_foot_xy_ras"])
fit=least_squares(residual,np.r_[xy,1.],bounds=(np.r_[xy-.065,.65],np.r_[xy+.065,1.50]))
placed=np.r_[fit.x[:2],z]
m=sv*fit.x[2]
Vmet=V*m
mesh.vertices=Vmet
mesh.export(out/"small_flask_textured_metric.glb")
mesh.convex_hull.export(out/"small_flask_metric_collision.obj")
W=np.eye(4); W[:3,3]=placed/scale
np.savez_compressed(out/"placed_asset.npz",T_world_flask=W,ras_units_per_meter=scale,source_frame=f)

def constrained_reprojection(mask, pose):
    uv=project(Vmet*scale+placed,pose)
    pred=np.zeros(mask.shape,dtype=np.uint8)
    polygons=np.rint(uv[mesh.faces]).astype(np.int32)
    for triangle in polygons:
        cv2.fillConvexPoly(pred,triangle,1)
    return float(np.count_nonzero(mask&(pred>0))/np.count_nonzero(mask|(pred>0))),pred
iou,pred=constrained_reprojection(mask,P)
held,other=constrained_reprojection(mask_other,poses[f+1])
img=cv2.imread(str(seed/"input/000000.jpg"))
for msk,color in ((mask,(30,245,95)),(pred,(240,145,50))):
    contours,_=cv2.findContours(msk.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img,contours,-1,color,1)
cv2.imwrite(str(out/"registered_asset_backprojection.png"),img)
report=dict(source_frame=f,heldout_source_frame=f+1,grounded_same_frame_silhouette_iou=iou,
            heldout_silhouette_iou=held,placed_origin_ras=placed.tolist(),
            origin_world_m=W[:3,3].tolist(),scale_ras_per_meter=scale,
            native_scale_m=sv,adjusted_asset_scale_m=m,
            size_xyz_mm=(mesh.extents*1000).tolist(),
            vertical_adjustment_deg=float(np.degrees(rot.magnitude())),
            collision_watertight=bool(mesh.convex_hull.is_watertight), 
            source_plane_z_ras=z,source_plane_z_m=z/scale,
            scope="same-model derived local metric scale, RGB-silhouette pose fitted to static black tabletop")
(out/"registered_asset.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))

