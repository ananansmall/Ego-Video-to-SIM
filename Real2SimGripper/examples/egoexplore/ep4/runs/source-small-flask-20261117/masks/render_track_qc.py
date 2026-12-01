from pathlib import Path
import cv2,numpy as np,math
RUN=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/source-small-flask-20261117')
FR=RUN/'source_frames/F531-840_sam3_720x368'
NPZ=RUN/'masks/sam3_tracker_point_track/small_flask_point_track.npz'
OUT=RUN/'masks/sam3_tracker_point_track/event_montage.jpg'
d=np.load(NPZ); frames=[531,542,552,573,585,599,621,624,625,640,668,699,707,741,755,777,783,797,804,810,824,825,840]
panels=[]
for f in frames:
 i=f-531; im=cv2.imread(str(FR/f'{i:06d}.jpg'))
 if d['observed'][i]:
  mask=d['masks'][i].astype(bool); over=im.copy();over[mask]=(0,255,255);im=cv2.addWeighted(over,.4,im,.6,0)
  x0,y0,x1,y1=d['bbox_xyxy'][i];cv2.rectangle(im,(x0,y0),(x1,y1),(255,255,255),1)
  label=f'F{f} area={int(d["mask_area_px"][i])}'
 else:label=f'F{f} NO OBSERVATION'
 cv2.rectangle(im,(0,0),(260,21),(0,0,0),-1);cv2.putText(im,label,(5,16),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
 panels.append(cv2.resize(im,(360,184),interpolation=cv2.INTER_AREA))
cols=4;rows=math.ceil(len(panels)/cols); canvas=np.zeros((rows*184,cols*360,3),np.uint8)
for i,p in enumerate(panels):canvas[(i//cols)*184:(i//cols+1)*184,(i%cols)*360:(i%cols+1)*360]=p
cv2.imwrite(str(OUT),canvas)
print(OUT)
