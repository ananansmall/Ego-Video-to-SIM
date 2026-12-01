#!/usr/bin/env python3
"""Localize SAM3-observed source frames against RAS using background-only matches."""
import argparse,csv,json,pickle
from pathlib import Path
import cv2,numpy as np

def match_anchor(query_kp,query_desc,row,matcher,K):
    frame,points,conf,kp,desc=row
    pairs=matcher.knnMatch(desc,query_desc,k=2)
    good=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
    if len(good)<12:return None
    best={}
    for m in good:
        if m.trainIdx not in best or m.distance<best[m.trainIdx].distance:best[m.trainIdx]=m
    ms=list(best.values());px=np.rint([kp[m.queryIdx].pt for m in ms]).astype(int)
    uv=np.asarray([query_kp[m.trainIdx].pt for m in ms],np.float64)
    x=np.clip(px[:,0],0,points.shape[1]-1);y=np.clip(px[:,1],0,points.shape[0]-1)
    xyz=points[y,x].astype(np.float64);q=conf[y,x]
    v=np.isfinite(xyz).all(1)&np.isfinite(uv).all(1)&(q>=np.nanmedian(conf))
    xyz,uv=xyz[v],uv[v]
    if len(xyz)<12:return None
    ok,r,t,ii=cv2.solvePnPRansac(xyz,uv,K,None,iterationsCount=600,reprojectionError=3.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or ii is None or len(ii)<10:return None
    ix=ii.ravel();r,t=cv2.solvePnPRefineLM(xyz[ix],uv[ix],K,None,r,t)
    err=np.linalg.norm(cv2.projectPoints(xyz[ix],r,t,K,None)[0][:,0]-uv[ix],axis=1)
    T=np.eye(4);T[:3,:3]=cv2.Rodrigues(r)[0];T[:3,3]=t.ravel()
    return dict(reference_source_frame=int(frame),inliers=int(len(ix)),candidate_matches=int(len(xyz)),
      reprojection_median_px=float(np.median(err)),reprojection_p95_px=float(np.quantile(err,.95)),w2c=T.tolist())

def main():
    ap=argparse.ArgumentParser()
    for x in ('video','ras_map','sam3_tracks','sam3_mask_dir','ras_masks','windows','out'):ap.add_argument('--'+x.replace('_','-'),required=True)
    ap.add_argument('--step',type=int,default=5);ap.add_argument('--top-anchors',type=int,default=20)
    a=ap.parse_args();cv2.setNumThreads(1);cv2.setRNGSeed(709)
    with np.load(a.ras_map,allow_pickle=False) as z: rgb,frames,points,conf,K=(z[k] for k in ('rgb','source_frames','points','confidence','K_mean'))
    with open(a.ras_masks,'rb') as f: pre=pickle.load(f)
    dyn=['bottle','cup','beaker','glove']
    anchors=[];det=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.025);matcher=cv2.BFMatcher(cv2.NORM_L2)
    for i,(im,fr,xyz,q) in enumerate(zip(rgb,frames,points,conf)):
        allowed=np.full(im.shape[:2],255,np.uint8)
        for cat in dyn:
            for inst in pre['all_masks'].get(cat,[]):
                for e in inst:
                    if int(e['frame_id'])==i: allowed[np.asarray(e['mask'],bool)]=0
        kp,des=det.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),allowed)
        if des is not None and len(kp)>=12: anchors.append((int(fr),xyz,q,kp,des))
    cfg=json.load(open(a.windows)); bounds=cfg['windows']
    with open(a.sam3_tracks,newline='') as f: trackrows=list(csv.DictReader(f))
    cover={}
    for r in trackrows:
        sf=int(r['source_frame'])
        if any(w['start_source_frame']<=sf<=w['end_source_frame'] for w in bounds):
            cover.setdefault(int(r['track_id']),[]).append(r)
    track_id=max(cover,key=lambda k:len(cover[k]));targetrows=cover[track_id]
    targetrows=[r for r in targetrows if (int(r['source_frame'])%a.step)==(int(targetrows[0]['source_frame'])%a.step)]
    # Use only exact SAM3 masks from the selected persistent ID; no propagated/fill masks.
    cap=cv2.VideoCapture(a.video);wanted={int(r['source_frame']):r for r in targetrows};rem=set(wanted);rows=[];fi=0
    try:
        while rem:
            ok,bgr=cap.read()
            if not ok:raise RuntimeError(f'missing requested source frame {min(rem)}')
            if fi in rem:
                r0=wanted[fi];qimg=cv2.cvtColor(cv2.resize(bgr,(rgb.shape[2],rgb.shape[1]),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                mask=cv2.imread(str(Path(a.sam3_mask_dir)/r0['mask']),cv2.IMREAD_GRAYSCALE)
                mask=cv2.resize(mask,(qimg.shape[1],qimg.shape[0]),interpolation=cv2.INTER_NEAREST)>0
                qmask=(~mask).astype(np.uint8)*255
                qkp,qdes=det.detectAndCompute(cv2.cvtColor(qimg,cv2.COLOR_RGB2GRAY),qmask);cand=[]
                if qdes is not None:
                    ranked=[]
                    for ar in anchors:
                        pair=matcher.knnMatch(ar[4],qdes,k=2)
                        n=sum(1 for ab in pair if len(ab)==2 and ab[0].distance<.75*ab[1].distance)
                        if n>=12:ranked.append((n,ar))
                    ranked.sort(key=lambda z:z[0],reverse=True)
                    for n,ar in ranked[:a.top_anchors]:
                        v=match_anchor(qkp,qdes,ar,matcher,K.astype(float))
                        if v is not None:v['ranked_match_count']=n;cand.append(v)
                cand.sort(key=lambda x:(x['inliers'],-x['reprojection_p95_px']),reverse=True)
                rows.append(dict(source_frame=fi,track_id=track_id,mask=r0['mask'],mask_confidence=float(r0['confidence']),mask_area_px=int(r0['area_px']),status='localized',**cand[0]) if cand else dict(source_frame=fi,track_id=track_id,mask=r0['mask'],status='unlocalized'))
                rem.remove(fi)
            fi+=1
    finally:cap.release()
    summary=[]
    for w in bounds:
        rs=[r for r in rows if w['start_source_frame']<=r['source_frame']<=w['end_source_frame']]
        good=[r for r in rs if r['status']=='localized']
        summary.append(dict(name=w.get('name'),samples=len(rs),localized=len(good),coverage=len(good)/len(rs) if rs else 0,p95_reprojection_px=float(np.quantile([x['reprojection_p95_px'] for x in good],.95)) if good else None,unlocalized=[x['source_frame'] for x in rs if x['status']!='localized']))
    out=dict(method='SIFT/RANSAC PnP against RAS background features; exact SAM3 ID masks excluded from query and RAS bottle/cup/beaker/glove instances excluded from anchors',sam3_track_id=track_id,anchor_count=len(anchors),stride=a.step,windows=summary,rows=rows)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

