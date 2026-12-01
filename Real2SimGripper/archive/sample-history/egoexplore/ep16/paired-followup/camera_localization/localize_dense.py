#!/usr/bin/env python3
"""Adaptive SIFT/PnP localization of source-frame queries against frozen RAS keyframes."""
import argparse, json
from pathlib import Path
import cv2
import numpy as np

def describe(detector, rgb):
    return detector.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)

def match_anchor(query_kp, query_desc, row, matcher, K):
    frame, image, points, conf, akp, adesc = row
    pairs = matcher.knnMatch(adesc, query_desc, k=2)
    good = [a for pair in pairs if len(pair) == 2 for a,b in [pair] if a.distance < .75*b.distance]
    if len(good) < 12: return None
    best = {}
    for m in good:
        if m.trainIdx not in best or m.distance < best[m.trainIdx].distance: best[m.trainIdx] = m
    matches = list(best.values())
    px = np.rint([akp[m.queryIdx].pt for m in matches]).astype(int)
    uv = np.asarray([query_kp[m.trainIdx].pt for m in matches], np.float64)
    x = np.clip(px[:,0], 0, points.shape[1]-1); y = np.clip(px[:,1], 0, points.shape[0]-1)
    xyz = points[y,x].astype(np.float64); q = conf[y,x]
    valid = np.isfinite(xyz).all(1) & np.isfinite(uv).all(1) & (q >= np.nanmedian(conf))
    xyz, uv = xyz[valid], uv[valid]
    if len(xyz) < 12: return None
    ok, r, t, inl = cv2.solvePnPRansac(xyz, uv, K, None, iterationsCount=600,
                                       reprojectionError=3.5, confidence=.999,
                                       flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 10: return None
    idx = inl.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[idx], uv[idx], K, None, r, t)
    proj = cv2.projectPoints(xyz[idx], r, t, K, None)[0][:,0]
    err = np.linalg.norm(proj-uv[idx], axis=1)
    T = np.eye(4); T[:3,:3] = cv2.Rodrigues(r)[0]; T[:3,3] = t.ravel()
    return dict(reference_source_frame=int(frame), inliers=int(len(idx)),
       candidate_matches=int(len(xyz)), reprojection_median_px=float(np.median(err)),
       reprojection_p95_px=float(np.quantile(err,.95)), w2c=T.tolist())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--video',type=Path,required=True); ap.add_argument('--ras-map',type=Path,required=True)
    ap.add_argument('--windows',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--step',type=int,default=6); ap.add_argument('--top-anchors',type=int,default=20)
    a=ap.parse_args(); cv2.setNumThreads(1); cv2.setRNGSeed(701)
    with np.load(a.ras_map,allow_pickle=False) as m:
        rgb,frames,points,conf,K=(m[k] for k in ('rgb','source_frames','points','confidence','K_mean'))
    detector=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.025); matcher=cv2.BFMatcher(cv2.NORM_L2)
    anchors=[]
    for image,frame,xyz,quality in zip(rgb,frames,points,conf):
        kp,desc=describe(detector,image)
        if desc is not None: anchors.append((int(frame),image,xyz,quality,kp,desc))
    cfg=json.loads(a.windows.read_text())
    wanted=sorted({f for win in cfg['windows'] for f in range(win['start_source_frame'],win['end_source_frame']+1,a.step)})
    cap=cv2.VideoCapture(str(a.video)); rows=[]; fi=0; wanted_set=set(wanted)
    try:
        while wanted_set:
            ok,bgr=cap.read()
            if not ok: raise RuntimeError(f'ended before requested frame {min(wanted_set)}')
            if fi in wanted_set:
                q=cv2.cvtColor(cv2.resize(bgr,(rgb.shape[2],rgb.shape[1]),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                qkp,qdesc=describe(detector,q); candidates=[]
                if qdesc is not None:
                    ranked=[]
                    for row in anchors:
                        if row[0]==fi: continue
                        pairs=matcher.knnMatch(row[5],qdesc,k=2)
                        n=sum(1 for pair in pairs if len(pair)==2 and pair[0].distance<.75*pair[1].distance)
                        if n>=12: ranked.append((n,row))
                    ranked.sort(key=lambda z:z[0],reverse=True)
                    for raw_n,row in ranked[:a.top_anchors]:
                        res=match_anchor(qkp,qdesc,row,matcher,K.astype(np.float64))
                        if res is not None: res['ranked_match_count']=int(raw_n); candidates.append(res)
                candidates.sort(key=lambda r:(r['inliers'], -r['reprojection_p95_px']),reverse=True)
                if candidates:
                    rows.append(dict(source_frame=int(fi),status='localized',**candidates[0],
                         alternate_candidates=len(candidates),localization_method='all-anchor SIFT ranking + RANSAC PnP'))
                else: rows.append(dict(source_frame=int(fi),status='unlocalized'))
                wanted_set.remove(fi)
            fi+=1
    finally: cap.release()
    summary=[]
    for win in cfg['windows']:
        rs=[r for r in rows if win['start_source_frame']<=r['source_frame']<=win['end_source_frame']]
        ok=[r for r in rs if r['status']=='localized']
        summary.append(dict(name=win.get('name'),source_frame_bounds=[win['start_source_frame'],win['end_source_frame']],
          localized=len(ok),samples=len(rs),coverage=float(len(ok)/len(rs)) if rs else 0.,
          p95_reprojection_px=float(np.quantile([r['reprojection_p95_px'] for r in ok],.95)) if ok else None,
          min_inliers=min((r['inliers'] for r in ok),default=None),
          unlocalized_frames=[r['source_frame'] for r in rs if r['status']!='localized']))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(source_video=str(a.video),ras_map=str(a.ras_map),
      method='all-anchor SIFT ranking; source-frame queries from evidence-defined windows',
      stride=a.step,anchor_count=len(anchors),windows=summary,rows=rows),indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()

