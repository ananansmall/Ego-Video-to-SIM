
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

root = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
ep = root / 'examples/egoexplore/ep5'
out = ep / 'replay-oven-agile.support-high/source_masks'
out.mkdir(exist_ok=True)
ras_repo = root / 'examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/ras-mainv3-20261112/ras_repo'
sys.path.insert(0, str(ras_repo))
os.chdir(ras_repo)
from src.models import load_sam3_image_model

ras = np.load(ep / 'registration-keyframes.ruwkkg2l/ras_raw.npz')
parser = argparse.ArgumentParser()
parser.add_argument("--early", action="store_true")
args = parser.parse_args()
boxes = {
    394: (.426, .160, .210, .270),
    405: (.430, .160, .210, .270),
    418: (.429, .155, .207, .269),
    430: (.429, .155, .207, .269),
    440: (.433, .154, .204, .268),
} if args.early else {
    447: (.420, .164, .165, .266),
    450: (.459, .191, .170, .274),
    455: (.438, .207, .177, .313),
}
model = load_sam3_image_model()
for frame, box in boxes.items():
    i = int(np.flatnonzero(ras['source_frames'] == frame)[0])
    image = ras['rgb'][i]
    if image.dtype != np.uint8:
        image = np.uint8(np.clip(np.rint(image * 255), 0, 255))
    h, w = image.shape[:2]
    state = model.set_image(Image.fromarray(image))
    state = model.set_text_prompt(state=state, prompt='glass flask')
    state = model.add_geometric_prompt(box=box, label=True, state=state)
    masks = state['masks'].detach().cpu().numpy().reshape((-1,h,w)) > 0
    np.savez_compressed(out / f'F{frame}_sam3_candidates.npz', masks=masks)
    base = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    panels = [base.copy()]
    data = []
    for k, mask in enumerate(masks):
        overlay = base.copy()
        overlay[mask] = (0.55 * base[mask] + 0.45 * np.array([35,140,255])).astype(np.uint8)
        cv2.putText(overlay, f'SAM3 candidate {k}', (8,27), cv2.FONT_HERSHEY_SIMPLEX, .7,(255,255,255),2)
        points = np.column_stack(np.nonzero(mask))
        data.append(dict(index=k, area_px=int(mask.sum()), bbox_xywh=list(cv2.boundingRect(points[:,::-1].astype(np.int32))) if len(points) else []))
        panels.append(overlay)
    cv2.imwrite(str(out/f'F{frame}_sam3_candidates.jpg'), np.hstack(panels))
    (out/f'F{frame}_mask_evidence.json').write_text(json.dumps(dict(source_frame=frame,ras_row=i,box_cxcywh_normalized=box,candidates=data),indent=2)+'\n')
    print(data, flush=True)
