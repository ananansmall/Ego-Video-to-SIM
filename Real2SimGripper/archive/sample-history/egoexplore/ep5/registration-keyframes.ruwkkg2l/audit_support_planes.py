from pathlib import Path
import json

import cv2
import numpy as np

raw=np.load('ras_raw.npz')
frames=raw['source_frames']
map_points=raw['points']
conf=raw['confidence']
_,h,w,_=map_points.shape
calib=json.load(open('camera_mount_local_floor_1.json'))
scale=calib['scale']
R=np.array(calib['rotation'])
t=np.array(calib['translation'])
source=("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/"
        "observation.images.camera_0/chunk-000/file-004.mp4")
video=cv2.VideoCapture(source)
groups={
    'counter': {303:(630,365,1000,430),363:(620,375,1010,450),
                584:(800,445,955,555),710:(620,135,930,220),
                745:(640,130,975,215),780:(620,130,925,215)},
    'oven_rack_candidates': {363:(805,28,1110,101),380:(770,175,1070,235),
                             394:(830,480,1080,535),405:(800,622,1060,688),
                             447:(850,730,1080,775),450:(845,740,1060,792)}
}
report={}
images=[]
for label,boxes in groups.items():
    group={}
    for frame,(x0,y0,x1,y1) in boxes.items():
        video.set(cv2.CAP_PROP_POS_FRAMES,frame)
        success,image=video.read()
        if not success:
            raise ValueError(frame)
        cv2.rectangle(image,(x0,y0),(x1,y1),(40,240,255),7)
        cv2.putText(image,f'F{frame} {label}',(20,55),0,1.5,(255,255,255),4)
        images.append(cv2.resize(image,(440,222)))
        idx=int(np.flatnonzero(frames==frame)[0])
        X=slice(round(x0*w/1920),round(x1*w/1920))
        Y=slice(round(y0*h/970),round(y1*h/970))
        pts=map_points[idx,Y,X].reshape(-1,3)
        c=conf[idx,Y,X].ravel()
        pts=scale*(pts[np.isfinite(pts).all(1)&(c>=np.quantile(c,.50))]@R.T)+t
        q=np.quantile(pts[:,2],[.05,.5,.95])
        center=np.median(pts,axis=0)
        _,_,vh=np.linalg.svd(pts-center,full_matrices=False)
        normal=vh[-1]
        normal*=np.sign(normal[2])
        err=np.abs((pts-center)@normal)
        spread=float(np.degrees(np.arccos(np.clip(normal[2],-1,1))))
        bins=np.arange(np.floor(q[0]*100)/100-.01,np.ceil(q[2]*100)/100+.02,.01)
        count,_=np.histogram(pts[:,2],bins)
        top=np.argsort(count)[-3:][::-1]
        group[str(frame)]=dict(pixel_roi=[x0,y0,x1,y1],center_m=center.tolist(),
                              height_quantiles_m=q.tolist(),normal=normal.tolist(),tilt_deg=spread,
                              plane_p95_mm=float(np.quantile(err,.95)*1000),
                              top_height_bins_m=[float(bins[i]+.005) for i in top],
                              top_bin_counts=[int(count[i]) for i in top])
        print(label,frame,np.round(q,3),round(spread,2),float(np.quantile(err,.95)*1000))
    report[label]=group
cv2.imwrite('support_rois_audit.jpg',np.vstack([np.hstack(images[i:i+3]) for i in range(0,len(images),3)]))
Path('support_plane_candidates.json').write_text(json.dumps(report,indent=2)+'\n')
