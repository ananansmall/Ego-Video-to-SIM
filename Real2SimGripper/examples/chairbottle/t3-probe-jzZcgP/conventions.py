import numpy as np
from pathlib import Path
b=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/ras-r1.rdYfGP")
z=np.load(b/"ras_map/ras_raw.npz"); m=json=None
# infer extrinsics saved by asset pipeline from raw-map w2c and final gravity rotation
ext=np.loadtxt(b/"ras/extrinsics/0.txt"); raw=z["w2c"][0]
# candidate raw w2c postmultiplied with coordinate alignment rotation (world frame transformed)
cal=np.array([[0.08181207099452556,-0.6868967937902007,0.7221354303178381],[-0.9963917414018518,-0.07279353418697078,0.043641712234460873],[0.022589437925098654,-0.7231001978020147,-0.6903736823148138]])
print("raw@invcal",np.round(raw@np.block([[cal.T,np.zeros((3,1))],[np.zeros((1,3)),np.ones((1,1))]]),4))
print("saved ext",np.round(ext,4))
