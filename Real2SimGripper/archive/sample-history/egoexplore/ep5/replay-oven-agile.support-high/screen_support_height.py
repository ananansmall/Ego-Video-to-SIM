
import csv,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
b=Path('examples/egoexplore/ep5')
s=b/'registration-keyframes.ruwkkg2l'
z=np.load(s/'ras_raw.npz');P=z['points'];C=z['confidence'];ids=z['source_frames']
r=json.loads((s/'camera_mount_local_floor_1.json').read_text());R=np.array(r['rotation']);t=np.array(r['translation'])
out=b/'replay-oven-agile.support-high'
# Query temporal spatial persistence in a narrow tube around the fitted flask XYs.
records=[]
for f in (394,405,418,430,440,447,450,455,462,469,480,493):
 if f not in ids:continue
 i=int(np.flatnonzero(ids==f)[0]); W=P[i]*r['scale']@R.T+t
 x,y,h=W.transpose(2,0,1)
 box=(x>=-5.46)&(x<=-5.17)&(y>=1.49)&(y<=1.64)&(C[i]>1.4)
 for center in (1.22,1.30,1.385):
  q=W[box&(np.abs(h-center)<=.015)]
  if len(q)<8:continue
  _,_,vh=np.linalg.svd(q-q.mean(0),full_matrices=False)
  n=vh[-1]*np.sign(vh[-1,2]);p95=float(np.quantile(abs((q-q.mean(0))@n),.95)*1000)
  qxy=np.unique(np.floor((q[:,:2]-[-5.46,1.49])/.01).astype(int),axis=0)
  records.append(dict(frame=f,height_band_center_m=center,point_count=len(q),xy_1cm_cells=len(qxy),
        xyz_extent_m=np.ptp(q,axis=0).tolist(),normal_tilt_deg=float(np.rad2deg(np.arccos(np.clip(n[2],-1,1)))),
        within_band_plane_fit_p95_mm=p95))
data={'scope':'Sparse-map in-footprint occupancy. Height selection biases plane normal; this is a candidate-screen and cannot certify a supporting shelf.',
      'xy_bounds_m':[[-5.46,1.49],[-5.17,1.64]],'band_half_height_m':.015,'records':records}
(out/'support_height_occupancy.json').write_text(json.dumps(data,indent=2)+'\n')
for r in records:
 if r['frame'] in (394,447,455,462,469):
  print(r['frame'],r['height_band_center_m'],r['xy_1cm_cells'],np.round(r['xyz_extent_m'],3).tolist(),round(r['normal_tilt_deg'],1))
