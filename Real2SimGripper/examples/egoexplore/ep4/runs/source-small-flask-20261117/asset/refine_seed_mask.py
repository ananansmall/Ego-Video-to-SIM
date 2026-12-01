import cv2,json
import numpy as np
from pathlib import Path
from scipy import ndimage
p=Path("examples/egoexplore/ep4/runs/source-small-flask-20261117/asset/depth_seed_530")
a=np.load(p/"same_frame_mask.npz")
image=cv2.imread(str(p/"input/000000.jpg"))
mask=a["mask"].astype(bool)
v=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[...,2]
rim=ndimage.binary_dilation(mask,iterations=6)&~ndimage.binary_dilation(mask,iterations=1)
threshold=np.quantile(v[rim],.8)+10.
candidate=ndimage.binary_fill_holes(ndimage.binary_closing(mask&(v>=threshold),iterations=2))&mask
L,n=ndimage.label(candidate); counts=np.bincount(L.ravel());counts[0]=0
good=L==np.argmax(counts)
assert .45*mask.sum()<=good.sum()<=mask.sum()
np.savez_compressed(p/"same_frame_mask_raw_sam3.npz",source_frame=a["source_frame"],mask=mask)
np.savez_compressed(p/"same_frame_mask.npz",source_frame=a["source_frame"],mask=good)
overlay=image.copy()
overlay[good]=(.4*overlay[good]+.6*np.array([0,255,255])).astype(np.uint8)
cv2.imwrite(str(p/"mask_overlay_clean.png"),overlay)
print({"mask_raw":int(mask.sum()),"mask_after_dark_desk_rejection":int(good.sum()),"initial_roi_luminance_threshold":float(threshold)})

