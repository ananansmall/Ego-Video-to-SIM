from pathlib import Path
import csv, json, sys
import cv2
import numpy as np
import trimesh

root = Path(sys.argv[1])
d = np.load(root/"stage0-replay/stage0_trace.npz",allow_pickle=False)
frames = d["src_frames"]
raw = np.load(root/"paired-followup/dense_map/ras_dense_merged.npz",allow_pickle=False)
ras_frames=raw["source_frames"]
points=raw["points"]
c=raw["confidence"]
alignment=json.loads((root/"full_video/ras/coordinate_alignment.json").read_text())
rot,offset=np.array(alignment["R"]),np.array(alignment["t"])
scale=json.loads((root/"stage0-replay/stage0_provenance.json").read_text())["raw_RAS_scale_m_per_unit"]
m=root/"paired-followup/identity_sam3_full_windows"
masks={int(row["source_frame"]):row["mask"] for row in csv.DictReader((m/"tracks.csv").open()) if int(row["track_id"])==0}
asset=trimesh.load(root/"stage0-replay/bottle_metric.glb",force="mesh")
out=[]
for requested in map(int,sys.argv[2:]):
    idx=np.flatnonzero(ras_frames==requested)
    if not len(idx) or requested not in masks:
        continue
    j=int(idx[0]); i=int(np.argmin(abs(frames-requested)))
    T=d["T_world_object"][i]
    bottom=(asset.vertices@T[:3,:3].T+T[:3,3])[:,2].min()
    p=(points[j]@rot.T+offset)*scale
    mask=cv2.imread(str(m/masks[requested]),cv2.IMREAD_GRAYSCALE)
    hh,ww=p.shape[:2]
    mask=cv2.resize(mask,(ww,hh),interpolation=cv2.INTER_NEAREST)>0
    y,x=np.where(mask)
    yy,xx=np.indices((hh,ww))
    close=(np.abs(xx-np.median(x))<75)&(yy>=y.max()-8)&(yy<y.max()+55)&~mask
    good=np.isfinite(p).all(2)&(c[j]>=np.nanquantile(c[j],.45))
    dx=np.gradient(p,axis=1); dy=np.gradient(p,axis=0)
    normal=np.cross(dx,dy)
    horizontal=np.abs(normal[...,2])/(np.linalg.norm(normal,axis=2)+1e-9)>.86
    keep=good&close&horizontal
    z=p[keep,2]
    edges=np.arange(.6,1.5,.018)
    histogram,_=np.histogram(z,bins=edges)
    peaks=np.argsort(histogram)[-3:][::-1]
    record=dict(source_frame=requested, sampled_stage0_frame=int(frames[i]),
                object_bottom_m=float(bottom), surface_votes=int(keep.sum()),
                horizontal_surface_peaks=[dict(height_m=float(edges[k]+.009),votes=int(histogram[k]),
                mesh_bottom_delta_m=float(bottom-edges[k]-.009)) for k in peaks if histogram[k]>10])
    out.append(record)
print(json.dumps(out,indent=2))
(root/"source-reprojection"/"surface_probe.json").write_text(json.dumps(out,indent=2)+"\n")
