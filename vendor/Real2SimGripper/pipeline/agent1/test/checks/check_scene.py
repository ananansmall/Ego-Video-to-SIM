"""Read the delivered GLB and validate the gravity registration as a rigid transform."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ras", type=Path)
    ras = parser.parse_args().ras
    scene = trimesh.load(ras / "final_scene.glb", force="scene", process=False)
    alignment = json.loads((ras / "coordinate_alignment.json").read_text())
    rotation = np.asarray(alignment["R"])
    translation = np.asarray(alignment["t"])
    if rotation.shape != (3, 3) or translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("Invalid scene registration dimensions or translation")
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1e-5)
    if not scene.geometry or not np.isfinite(scene.bounds).all():
        raise ValueError("Empty GLB or invalid scene bounds")
    print("PASS: readable scene and rigid registration", alignment["alignment_stage"], len(scene.geometry))


if __name__ == "__main__":
    main()
