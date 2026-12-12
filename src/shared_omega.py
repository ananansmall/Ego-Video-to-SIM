"""Share raw, pre-alignment VGGT-Omega data between RAS processes."""
import hashlib
from pathlib import Path
import time
import numpy as np


def predict_shared(video, max_frames, resolution, cache_dir, device):
    import torch
    import trimesh
    from src import vggt_omega_predict as omega
    import vggt_omega
    from src.vggt_omega_cache import VGGTOmegaPredictionCache, build_identity

    start = time.monotonic()
    digest = hashlib.sha256()
    package = Path(next(iter(vggt_omega.__path__)))
    for path in [Path(__file__), Path(omega.__file__), *sorted(package.rglob('*.py'))]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    identity = build_identity(
        video, model_version='omega-raw-v1-' + digest.hexdigest(),
        weights_path=omega.CHECKPOINT_PATH, digest_dir=cache_dir,
        sampling={'max_frames': int(max_frames), 'selection': 'ffmpeg-vsync0-linspace-int'},
        resolution={'image_resolution': int(resolution)},
        extra={'torch': str(torch.__version__), 'device': str(device)})
    ready = time.monotonic()

    def compute():
        frames = omega.load_vggt_omega_frames(video, max_frames, image_resolution=resolution).to(device)
        model = omega.load_vggt_omega_model().to(device)
        with torch.no_grad():
            data = omega.vggt_omega_predict(frames, model)
        cloud = data.pop('point_cloud_data')
        data['pcd_vertices'] = np.asarray(cloud.vertices)
        data['pcd_colors'] = np.asarray(cloud.colors)
        return data

    data, hit = VGGTOmegaPredictionCache(cache_dir).get_or_compute(identity, compute)
    xyz = data.pop('pcd_vertices')
    rgb = data.pop('pcd_colors')
    data['point_cloud_data'] = trimesh.PointCloud(xyz, colors=rgb if len(rgb) else None)
    print(f"[omega] hit={hit} frames={len(data['colors'])} identity_s={ready-start:.3f} "
          f"total_s={time.monotonic()-start:.3f}", flush=True)
    return data
