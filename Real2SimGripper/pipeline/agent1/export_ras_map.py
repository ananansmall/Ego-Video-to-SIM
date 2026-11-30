"""Export the sampled camera frames and raw VGGT-Omega world from the native RAS backend."""
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=50)
    args = parser.parse_args()

    from imageio_ffmpeg import count_frames_and_secs
    from src.vggt_omega_predict import load_vggt_omega_frames, load_vggt_omega_model, vggt_omega_predict

    total, _ = count_frames_and_secs(str(args.video))
    count = min(total, args.max_frames) if args.max_frames > 0 else total
    if count < 2:
        raise ValueError("RAS camera alignment needs at least two source frames")
    source_frames = np.linspace(0, total - 1, count, dtype=int)
    frames = load_vggt_omega_frames(str(args.video), count)
    if len(frames) != count:
        raise ValueError("RAS frame count differs from the decoded source-frame axis")
    model = load_vggt_omega_model(str(args.checkpoint)).cuda()
    data = vggt_omega_predict(frames.cuda(), model)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "ras_raw.npz", source_frames=source_frames, w2c=data["extrinsics"],
                        K_mean=data["intrinsic"], depth=data["depths"], rgb=data["colors"],
                        confidence=data["world_points_conf"], points=data["world_points"])


if __name__ == "__main__":
    main()
