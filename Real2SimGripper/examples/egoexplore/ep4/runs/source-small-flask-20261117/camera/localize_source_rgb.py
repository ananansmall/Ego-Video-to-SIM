"""Relocalize source RGB in the RAS map and compare depths at the same pixels."""
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path.cwd()/"examples/egoexplore/video_to_r1"))
from probe_ras_camera_pnp import fit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("video","ras-cache","ras-meta","ef3r","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--stride", type=int, default=1)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    with args.ras_cache.open("rb") as f:
        map_data=pickle.load(f)
    with np.load(args.ras_meta,allow_pickle=False) as meta:
        confidence=meta["world_points_conf"]
        intrinsic=meta["intrinsic"].astype(float)
    ras_rgb=map_data["images_dict"]
    pts=map_data["world_points"]
    h,w=pts[0].shape[:2]
    ef=torch.load(args.ef3r,map_location="cpu",weights_only=True)
    assert Path(ef["video_path"]).resolve()==args.video.resolve()
    video=cv2.VideoCapture(str(args.video))
    total=int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    assert total==len(ef["source_frame_indices"])
    assert 0<=args.start<args.stop<=total
    anchor_frames=np.linspace(0,total-1,len(pts)).astype(int)
    detector, matcher=cv2.SIFT_create(nfeatures=1300),cv2.BFMatcher()
    gray=lambda im: cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    anchors=[]
    for j,F in enumerate(anchor_frames):
        if F<args.start-180 or F>=args.stop+180:
            continue
        kp,desc=detector.detectAndCompute(gray(ras_rgb[j]),None)
        anchors.append((int(F),kp,desc,pts[j],confidence[j]))
    depth_indexes={int(f):i for i,f in enumerate(ef["depth_frame_indices"]) if args.start<=f<args.stop}
    z=np.asarray(ef["depth_metric_global"])
    econf=np.asarray(ef["depth_confidence_global"])
    want=set(range(args.start,args.stop,args.stride))|set(depth_indexes)
    observed={}
    poses, row, depth_pairs = [], [], []
    video.set(cv2.CAP_PROP_POS_FRAMES,args.start)
    for frame in range(args.start,args.stop):
        ok,bgr=video.read()
        if not ok:
            raise ValueError("source decode ended early")
        if frame not in want:
            continue
        rgb=cv2.cvtColor(cv2.resize(bgr,(w,h)),cv2.COLOR_BGR2RGB)
        closest=sorted(anchors,key=lambda a:abs(a[0]-frame))[:4]
        # Held-out exact-frame validation always uses another frame as its 3D map.
        train=[a for a in closest if a[0]!=frame]
        guess=fit(rgb,train,detector,matcher,intrinsic)
        if guess is None:
            row.append(dict(source_frame=frame, valid=False))
            continue
        inliers, matched_frame, p95, w2c=guess
        c=-w2c[:3,:3].T@w2c[:3,3]
        other=fit(rgb,[a for a in train if a[0]!=matched_frame],detector,matcher,intrinsic)
        stats=dict(source_frame=frame, valid=True, inliers=inliers,
                   best_anchor=matched_frame, held_out_map=(frame in anchor_frames), inlier_p95_px=p95)
        if other is not None:
            n2,f2,e2,p2=other
            c2=-p2[:3,:3].T@p2[:3,3]
            stats.update(independent_anchor=f2,independent_inliers=n2,independent_p95_px=e2,
                         between_map_center_disagreement_ras=float(np.linalg.norm(c-c2)),
                         between_map_angle_disagreement_deg=float(np.degrees(Rotation.from_matrix(p2[:3,:3]@w2c[:3,:3].T).magnitude())))
        row.append(stats)
        poses.append(w2c)
        observed[frame]=len(poses)-1
        if frame not in depth_indexes:
            continue
        g=depth_indexes[frame]
        if not bool(ef["depth_metric_valid_global"][g]):
            continue
        # Color feature observations are in the same decoded RGB frame as EF3R depth.
        kp,desc=detector.detectAndCompute(gray(rgb),None)
        anchor=next(a for a in train if a[0]==matched_frame)
        _,a_kp,a_desc,points,conf=anchor
        almost=[a for a,b in matcher.knnMatch(a_desc,desc,k=2) if a.distance<.73*b.distance]
        pixels=np.rint([a_kp[m.queryIdx].pt for m in almost]).astype(int)
        q=np.asarray([kp[m.trainIdx].pt for m in almost],float)
        X,Y=pixels.T
        map_xyz=points[Y,X].astype(float)
        P=map_xyz@w2c[:3,:3].T+w2c[:3,3]
        proj=P@intrinsic.T
        proj=proj[:,:2]/proj[:,2:]
        miss=np.linalg.norm(proj-q,axis=1)
        eh,ew=z[g].shape
        xu=np.clip(np.rint(q[:,0]/w*ew).astype(int),0,ew-1)
        yu=np.clip(np.rint(q[:,1]/h*eh).astype(int),0,eh-1)
        Z=z[g,yu,xu]
        keep=(miss<2.0)&(conf[Y,X]>=np.nanmedian(conf))&(Z>.05)&(P[:,2]>.01)
        keep&=np.isfinite(Z)&np.isfinite(P[:,2])&(econf[g,yu,xu]>=np.nanpercentile(econf[g],30))
        if keep.sum()>=12:
            depth_pairs.append((frame,Z[keep],P[keep,2]))
    return finish(args, row, poses, observed, depth_pairs, intrinsic, [h,w])


def finish(args,row,poses,observed,depth_pairs,intrinsic,hw):
    frames=np.array(sorted(observed),int)
    if not len(frames):
        raise ValueError("no source frames could be relocalized")
    np.savez_compressed(args.out/"camera_poses_ras.npz",source_frames=frames,w2c=np.array(poses),
                        image_hw=hw,intrinsic=intrinsic)
    (args.out/"frame_quality.json").write_text(json.dumps(row,indent=2)+"\n")
    ratio=lambda q: np.median(np.concatenate([y/x for _,x,y in q]))
    z_rows=[]
    for test, x, y in depth_pairs:
        train=[d for d in depth_pairs if d[0]!=test]
        if not train:
            break
        scale=ratio(train)
        z_rows.append(dict(source_frame=test,pairs=len(x),same_frame_median_scale=float(np.median(y/x)),
            cross_frame_scale=float(scale),
            held_out_depth_p50_mm=float(np.median(abs(y/scale-x))*1000),
            held_out_depth_p95_mm=float(np.quantile(abs(y/scale-x),.95)*1000)))
    scale=float(ratio(depth_pairs)) if depth_pairs else None
    audit=dict(scope="Candidate scale from aligned RAS-to-raw-RGB per-frame PnP and same-frame EF3R metric depth. Plane/depth residuals and temporal checks are required before using the solution.",
               query_interval=[args.start,args.stop],stride=args.stride,
               localized_frames=len(frames),query_frames=len(row),
               inlier_reprojection_p95_px=float(np.quantile([r["inlier_p95_px"] for r in row if r["valid"]],.95)),
               ras_units_per_ef3r_meter=scale,same_pixel_depth_leave_one_view_out=z_rows)
    if z_rows:
        audit["p95_of_leave_one_view_out_depth_p95_mm"]=float(np.quantile([r["held_out_depth_p95_mm"] for r in z_rows],.95))
    (args.out/"depth_scale_probe.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps({k:v for k,v in audit.items() if k!="same_pixel_depth_leave_one_view_out"},indent=2),flush=True)


if __name__=="__main__":
    main()

