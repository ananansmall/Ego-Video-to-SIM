from pathlib import Path
import cv2,numpy as np
R=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/source-small-flask-20261117');FR=R/'source_frames/F531-840_sam3_720x368';D=np.load(R/'masks/sam3_tracker_point_track/small_flask_point_track.npz')
fs=[531,542,552,573,621,699,777,804,825,840]; rows=[]
for f in fs:
 i=f-531;im=cv2.imread(str(FR/f'{i:06d}.jpg'))
 if D['observed'][i]:
  m=D['masks'][i].astype(bool);ov=im.copy();ov[m]=(0,255,255);im=cv2.addWeighted(ov,.4,im,.6,0);x0,y0,x1,y1=D['bbox_xyxy'][i];cv2.rectangle(im,(x0,y0),(x1,y1),(255,255,255),1);txt=f'F{f} observed area={int(D["mask_area_px"][i])}'
 else:txt=f'F{f} no obs'
 cv2.rectangle(im,(0,0),(350,25),(0,0,0),-1);cv2.putText(im,txt,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1,cv2.LINE_AA);rows.append(im)
canvas=np.zeros((368*4,720*3,3),np.uint8)
for i,im in enumerate(rows): canvas[(i//3)*368:(i//3+1)*368,(i%3)*720:(i%3+1)*720]=im
cv2.imwrite(str(R/'masks/sam3_tracker_point_track/event_keyframes.jpg'),canvas)
