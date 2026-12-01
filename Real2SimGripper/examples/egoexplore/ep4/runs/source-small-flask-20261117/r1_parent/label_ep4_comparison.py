"""Label the exact decoded source rows and R1 simulation clock on the side-by-side MP4."""
import os,sys
from pathlib import Path
import imageio.v2 as io
import numpy as np
from PIL import Image,ImageDraw,ImageFont
p=Path(sys.argv[1])
video=p/"source_and_sim.mp4"
temp=p/"source_and_sim_with_labels.mp4"
trace=np.load(p/"multicontact_trace.npz",allow_pickle=False)
frames=trace["source_frames"];time=trace["sim_time_s"]
font=ImageFont.truetype("DejaVuSans.ttf",18)
with io.get_reader(video) as r,io.get_writer(temp,fps=float(r.get_meta_data()["fps"]),quality=8,macro_block_size=8) as w:
    count=0
    for frame,f,t in zip(r,frames,time,strict=True):
        img=Image.fromarray(frame);d=ImageDraw.Draw(img)
        d.rectangle((0,0,img.width,36),fill=(16,22,29))
        d.text((12,8),f"EP4 SOURCE | F{f:04d}",font=font,fill="white")
        d.text((424,8),"R1 PHYSICS | SOURCE SMALL FLASK",font=font,fill="white")
        d.text((1181,8),f"sim {t:05.2f}s",font=font,fill=(211,230,242))
        w.append_data(np.asarray(img))
        count+=1
assert count==len(frames)
os.replace(temp,video)

