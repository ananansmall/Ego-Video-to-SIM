import cv2
from PIL import Image, ImageDraw
p='/cto_studio/linzhengan/3d_ws/7.mp4'
cap=cv2.VideoCapture(p)
frames=[89,91,93,95,97,99,101,103]
sheet=Image.new('RGB',(320*4,200*2))
draw=ImageDraw.Draw(sheet)
for i, k in enumerate(frames):
    cap.set(cv2.CAP_PROP_POS_FRAMES,k)
    ok,a=cap.read()
    if not ok:
        continue
    f=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB)); f.thumbnail((320,180))
    x,y=i%4*320,i//4*200
    sheet.paste(f,(x,y))
    draw.text((x+5,y+3),f'F{k}',fill=(255,255,0))
sheet.save('/tmp/ras_r1_7_release.jpg')
