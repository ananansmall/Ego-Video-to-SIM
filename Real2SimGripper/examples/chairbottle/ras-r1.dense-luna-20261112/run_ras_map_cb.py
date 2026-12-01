"""Use ReplicateAnyScene's VGGT-Omega stage on selected chairbottle source RGB frames."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from src.vggt_omega_predict import (
    load_vggt_omega_model, vggt_omega_predict, load_and_preprocess_images,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frames = np.union1d(np.arange(0, 592, 10),
                        [12, 150, 160, 167, 180, 184, 198, 200, 517, 588, 591])
    with TemporaryDirectory(dir=args.output) as tmp:
        cap = cv2.VideoCapture(str(args.video))
        if not cap.isOpened():
            raise ValueError(f'Cannot decode {args.video}')
        names = []
        wanted = set(frames.tolist())
        try:
            if (not np.isclose(cap.get(cv2.CAP_PROP_FPS), 30.)
                    or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != 592):
                raise ValueError('Expected the 592-frame, 30fps chairbottle source')
            for frame_id in range(int(frames[-1]) + 1):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Decode stopped at source frame {frame_id}')
                if frame_id in wanted:
                    image = Path(tmp) / f'{frame_id:03d}.jpg'
                    Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(image, quality=96)
                    names.append(str(image))
        finally:
            cap.release()
        images = load_and_preprocess_images(names, image_resolution=512)
    model = load_vggt_omega_model(str(args.checkpoint)).to('cuda')
    prediction = vggt_omega_predict(images.to('cuda'), model)
    prediction['point_cloud_data'].export(str(args.output / 'ras_raw.ply'))
    np.savez(args.output / 'ras_raw.npz', source_frames=frames,
             w2c=prediction['extrinsics'], K_mean=prediction['intrinsic'],
             points=prediction['world_points'], rgb=prediction['colors'],
             confidence=prediction['world_points_conf'], depth=prediction['depths'])
    print('RAS mapping saved', len(frames), prediction['world_points'].shape, flush=True)


if __name__ == '__main__':
    main()
