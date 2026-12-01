"""Measure the stationary HOI4D carton from its visible aligned RGB-D samples."""
from pathlib import Path
import cv2,json,numpy as np

HERE=Path(__file__).parent
D=Path("/cto_studio/linzhengan/dataset/hoi4d/extracted/ZY20210800001_H1_C5_N15_S57_s03_T1")
h=np.load(HERE/"metric_hawor_hand.npz")
K,T=h["K"],h["T_fixture_from_camera"]
zt=json.loads((HERE/"metric_support.json").read_text())["table_height_at_roi_center_m"]

def capture(row,rect):
    l,r,t,b=rect
    rgb=cv2.imread(str(D/"images"/f"{row:05d}.png"))[t:b,l:r]
    depth=cv2.imread(str(D/"raw_depth"/f"{row:05d}.png"),-1)[t:b,l:r]*.001
    py,px=np.mgrid[t:b,l:r]
    p=np.stack((px,py,np.ones_like(px)),axis=-1) @ np.linalg.inv(K).T * depth[:,:,None]
    p=p@T[row,:3,:3].T+T[row,:3,3]
    above=p[:,:,2]-zt
    bgr=rgb.astype(float)
    # Pale carton and its darker label sit above the support. Reject most skin
    # pixels only at the placed observation, where the hand crosses the ROI.
    skin=(bgr[:,:,2]-bgr[:,:,0]>25)&(bgr[:,:,2]-bgr[:,:,1]>17)
    valid=(depth>.45)&(above>.023)&(above<.23)&~skin
    clean=cv2.morphologyEx(valid.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    n,lab,stats,cent=cv2.connectedComponentsWithStats(clean)
    if n<2: raise ValueError(f"no carton above tabletop at F{row}")
    group=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    sel=(lab==group)&valid
    return p[sel],(np.min(px[sel]),np.min(py[sel]),np.max(px[sel]),np.max(py[sel]))

def box(rows,rect):
    records=[capture(i,rect) for i in rows]
    all_pts=np.concatenate([x for x,_ in records])
    # Use the body band so the screw cap does not define the carton footprint.
    high=float(np.quantile(all_pts[:,2],.99)-zt)
    body=all_pts[(all_pts[:,2]-zt>.028)&(all_pts[:,2]-zt<.77*high)]
    median=np.median(body[:,:2],axis=0)
    body=body[np.linalg.norm(body[:,:2]-median,axis=1)<.072]
    scores=[]
    for deg in np.linspace(0,90,181,endpoint=False):
        th=np.deg2rad(deg)
        A=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
        pr=body[:,:2]@A
        lower,upper=np.quantile(pr,[.02,.98],axis=0)
        scores.append((np.prod(upper-lower),A,lower,upper,deg))
    score,A,lower,upper,deg=min(scores,key=lambda x:x[0])
    center=((lower+upper)*.5)@A.T
    return dict(frames=list(rows),pixels=[list(map(int,r)) for _,r in records],
                visible_point_count=len(all_pts),footprint_xy_m=(upper-lower).tolist(),
                height_m=high,center_xy_m=center.tolist(),yaw_deg=float(deg),
                min_visible_z_above_table_m=float(np.min(np.concatenate([x[:,2] for x,_ in records]))-zt))

start=box([0,5,10,15,20,25],(741,911,660,865))
goal=box([174,176,178,180,182,184,186],(1018,1162,710,880))
r={"scope":"local rectangular box fit to visible carton depth; cap omitted from collision footprint",
 "source_sequence":D.name,"table_height_m":zt,"start":start,"first_placement":goal}
(HERE/"carton_dims_probe.json").write_text(json.dumps(r,indent=2)+"\n")
print(json.dumps(r,indent=1))
