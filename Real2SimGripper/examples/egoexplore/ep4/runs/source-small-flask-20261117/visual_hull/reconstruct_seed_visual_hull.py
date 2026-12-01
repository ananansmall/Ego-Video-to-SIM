"""Reconstruct the visible exterior of the supported seed object and test held-out views."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy import ndimage


def project(points, w2c, K):
    camera=points@w2c[:3,:3].T+w2c[:3,3]
    pixels=camera@K.T
    with np.errstate(divide="ignore",invalid="ignore"):
        pixels=pixels[:,:2]/pixels[:,2:]
    return pixels,camera[:,2]


def anchor(mask, pose, K, z):
    y,x=np.where(mask)
    near=y>=np.quantile(y,.94)
    C=-pose[:3,:3].T@pose[:3,3]
    ray=pose[:3,:3].T@np.linalg.solve(K,[np.median(x[near]),max(y),1])
    if ray[2]>=-.05:
        raise ValueError("seed camera does not sufficiently look towards the support")
    d=(z-C[2])/ray[2]
    center=C+d*ray
    return center, (max(x)-min(x)+1)*d/K[0,0], (max(y)-min(y)+1)*d/K[1,1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("masks","cameras","support","scale","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    source_z=float(json.loads(args.support.read_text())["median_local_plane_z"])
    unit=float(json.loads(args.scale.read_text())["ras_per_ef3r_meter"])
    with np.load(args.cameras,allow_pickle=False) as d:
        cams={int(f):pose for f,pose in zip(d["source_frames"],d["w2c"])}
        K=d["intrinsic"]
        h,w=d["image_hw"]
    with np.load(args.masks,allow_pickle=False) as d:
        print("mask schema",[(k,d[k].shape) for k in d.files])
        frame=d["source_frames"]
        obs=d["observed"]
        masks=d["masks"]
    groups=[]
    for f,m,b in zip(frame,masks,obs):
        if not b or f not in cams:
            continue
        m=ndimage.binary_fill_holes(np.squeeze(m)>0)
        if m.shape!=(h,w) or m.sum()<100:
            continue
        c,dx,dz=anchor(m,cams[f],K,source_z)
        if groups:
            baseline,span=groups[0][-3:-1]
            if np.linalg.norm(c[:2]-baseline[:2])>span*.5 or not .6*span<=dx<=1.45*span:
                # Stop at the first reliable transition out of this supported seed pose.
                break
        groups.append((int(f),m,cams[f],c,dx,dz))
    if len(groups)<5:
        raise ValueError(f"Insufficient supported views: {len(groups)}")
    pick=np.linspace(0,len(groups)-1,min(24,len(groups))).astype(int)
    chosen=[groups[j] for j in pick]
    train=[v for j,v in enumerate(chosen) if j%4!=1]
    test=[v for j,v in enumerate(chosen) if j%4==1]
    xy=np.median([row[-3][:2] for row in train],axis=0)
    extent=float(np.median([row[-2] for row in train]))
    height=float(np.median([row[-1] for row in train]))
    dx=unit*.0015
    limits=[(xy[0]-extent,xy[0]+extent),(xy[1]-extent,xy[1]+extent),(source_z,source_z+2*height)]
    axes=[np.arange(lo,hi,dx) for lo,hi in limits]
    grid=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)
    vox=grid.reshape(-1,3)
    votes=np.zeros(len(vox),dtype=np.uint8)
    for f,m,C,_,_,_ in train:
        uv,z=project(vox,C,K)
        xy_int=np.rint(uv).astype(np.int32)
        ix,iy=xy_int.T
        select=(z>0)&(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
        votes[select]+=ndimage.binary_dilation(m)[iy[select],ix[select]]
    hull=(votes>=int(np.ceil(.9*len(train)))).reshape(grid.shape[:-1])
    comps,cnt=ndimage.label(hull)
    if cnt==0:
        raise ValueError("visual hull intersection is empty")
    counts=np.bincount(comps.ravel())
    hull=comps==(np.argmax(counts[1:])+1)
    mesh=trimesh.voxel.ops.matrix_to_marching_cubes(hull,pitch=dx)
    mesh.apply_translation([ax[0] for ax in axes])
    fit=[]
    for f,m,C,*_ in test:
        uv,z=project(mesh.vertices,C,K)
        polygons=np.rint(uv[mesh.faces]).astype(np.int32)
        support=np.zeros((h,w),dtype=np.uint8)
        for face in polygons:
            cv2.fillConvexPoly(support,face,1)
        both=int(np.count_nonzero(m&support.astype(bool)))
        union=int(np.count_nonzero(m|support.astype(bool)))
        fit.append(dict(source_frame=f,silhouette_iou=both/union))
    args.out.mkdir(parents=True,exist_ok=True)
    obj_origin=mesh.centroid.copy()
    obj_origin[2]=mesh.bounds[0,2]
    mesh.apply_translation(-obj_origin)
    mesh.apply_scale(1/unit)
    mesh.export(args.out/"small_flask_visual_hull.obj")
    mesh.convex_hull.export(args.out/"small_flask_collision_hull.obj")
    poses=np.array([row[3][:2] for row in train])
    result=dict(scope="geometry from stationary SAM3 silhouettes, RAS camera poses and calibrated support; metric conversion follows local EF3R depth and remains uncertainty bound",
          extent_xyz_mm=(mesh.extents*1000).tolist(),
          placed_origin_ras=obj_origin.tolist(),support_z_ras=source_z,
          mask_frames_observed=len(groups),used_source_frames=[row[0] for row in train],
          withheld_silhouettes=fit,minimum_withheld_iou=min(row["silhouette_iou"] for row in fit),
          camera_baseline_ras=float(np.max(np.ptp(np.array([-row[2][:3,:3].T@row[2][:3,3] for row in chosen]),axis=0))),
          supported_anchor_centers_span_ras=np.ptp(poses,axis=0).tolist(),
          vertex_count=len(mesh.vertices),face_count=len(mesh.faces),watertight=bool(mesh.is_watertight))
    (args.out/"visual_hull_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()

