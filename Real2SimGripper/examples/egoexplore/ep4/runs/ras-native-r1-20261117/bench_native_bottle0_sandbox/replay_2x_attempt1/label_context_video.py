from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
src=Path(__file__).parent/'source_context_r1_unlabeled.mp4'
out=Path(__file__).parent/'source_context_r1_sandbox_labeled.mp4'
reader=imageio.get_reader(str(src)); fps=float(reader.get_meta_data()['fps'])
writer=imageio.get_writer(str(out),fps=fps,macro_block_size=8,quality=8)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
try:
 for frame in reader:
  image=Image.fromarray(frame).convert('RGB'); draw=ImageDraw.Draw(image)
  draw.rectangle((0,0,image.width,36),fill=(8,12,18))
  draw.text((12,8),'SOURCE CONTEXT ONLY | EP4 F531–840',font=font,fill=(255,255,255))
  draw.text((650,8),'R1 SANDBOX ONLY | native bottle_0 (large flask)',font=font,fill=(255,220,90))
  draw.rectangle((0,image.height-28,image.width,image.height),fill=(8,12,18))
  draw.text((12,image.height-24),'No source hand target; source small pear flask absent from native mesh; release gate did not authorize.',font=small,fill=(255,185,125))
  writer.append_data(np.asarray(image))
finally:
 reader.close(); writer.close()
