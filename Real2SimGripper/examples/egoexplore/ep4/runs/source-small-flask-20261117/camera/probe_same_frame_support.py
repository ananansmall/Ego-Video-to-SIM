"""Check same-frame metric depth against the same native RAS support patch."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("geometry","cameras","ef3r","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    plan=json.loads(args.geometry.read_text())
    bounds=np.asarray(plan["tabletop_bounds_xy"])
    support_z=float(plan["candidate_tabletop_height"])
    ef=torch.load(args.ef3r,map_location="cpu",weights_only=True)
    frames=np.asarray(ef["depth_frame_indices"],int)
    e_depth=np.asarray(ef["depth_metric_global"])
    e_conf=np.asarray(ef["depth_confidence_global"])
    e_valid=np.asarray(ef["depth_metric_valid_global"],bool)
    cap=cv2.VideoCapture(str(ef["video_path"]))
    z=[]; x=[]; IDs=[]
    with np.load(args.cameras,allow_pickle=False) as f:
        pose={int(k):v for k,v in zip(f["source_frames"],f["w2c"])}
        h,w=f["image_hw"]; K=f["intrinsic"]
    for i,F in enumerate(frames):
        if F not in pose or not e_valid[i]:
            continue
        w2c=pose[F]; R=w2c[:3,:3]
        C=-R.T@w2c[:3,3]
        hh,ww=e_depth[i].shape
        y,u=np.mgrid[:hh,:ww]
        pixels=np.stack([(u+.5)*w/ww-.5,(y+.5)*h/hh-.5,np.ones_like(u)],axis=-1)
        ray=pixels@np.linalg.inv(K).T@R
        with np.errstate(divide="ignore",invalid="ignore"):
            table_depth=(support_z-C[2])/ray[...,2]
            P=C+table_depth[...,None]*ray
        valid=(np.all(P[...,:2]>=bounds[:,0],axis=-1)&np.all(P[...,:2]<=bounds[:,1],axis=-1)
               &(table_depth>.05)&np.isfinite(e_depth[i])&(e_depth[i]>.05)
               &(e_conf[i]>=np.nanquantile(e_conf[i],.40)))
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(F))
        ok,img=cap.read()
        assert ok
        val=cv2.resize(img,(ww,hh)).mean(axis=-1)
        valid&=val<105
        Z=e_depth[i][valid]; D=table_depth[valid]
        if len(Z)<50:
            continue
        r=np.median(D/Z)
        inlier=abs(D/Z-r)<.15*r
        if inlier.sum()<50:
            continue
        z.append(D[inlier]);x.append(Z[inlier]);IDs.append(int(F))
    if len(IDs)<3:
        raise SystemExit("insufficient static same-frame support matches")
    ratio=lambda idx:float(np.median(np.concatenate([z[j]/x[j] for j in idx])))
    summary=[]
    ii=np.arange(len(IDs))
    for j,F in enumerate(IDs):
        scale=ratio(ii[ii!=j])
        res=abs(z[j]/scale-x[j])*1000
        summary.append(dict(source_frame=F,support_depth_pairs=len(res),scale_this_frame=ratio([j]),
                            scale_other_frames=scale,heldout_depth_p50_mm=float(np.median(res)),
                            heldout_depth_p95_mm=float(np.quantile(res,.95))))
    report=dict(scope="Source same-frame depth at projected surveyed support patch. Units depend on EF3R metric depth. This is a scale cross-check, not full scene alignment.",
                ras_per_ef3r_meter=ratio(ii),frames=len(IDs),
                median_of_per_view_depth_p95_mm=float(np.median([i["heldout_depth_p95_mm"] for i in summary])),
                p95_of_per_view_depth_p95_mm=float(np.quantile([i["heldout_depth_p95_mm"] for i in summary],.95)),
                per_frame=summary,support_height_ras=support_z)
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="per_frame"},indent=2))

if __name__=="__main__":
    main()

