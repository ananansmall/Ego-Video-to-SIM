"""Compare native AGILE object masks against exact source SAM3 observations."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def rasterize(mesh, pose, intrinsic, shape):
    camera = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
    scaled = camera @ intrinsic.T
    valid = (camera[:, 2] > .01).all()
    image = np.zeros(shape, np.uint8)
    if valid:
        uv = np.rint(scaled[:, :2] / scaled[:, 2, None]).astype(np.int32)
        for triangle in uv[mesh.faces]:
            cv2.fillConvexPoly(image, triangle, 1)
    return image.astype(bool)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("attempt", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    log = json.loads((a.result / "scene_input.json").read_text())
    mapping = {int(idx): int(f) for idx, f in log["frames_map"].items()}
    intrinsic = np.asarray(log["camera_K"], dtype=float)
    before = np.load(a.attempt / "seed_aligned/object_poses.npz", allow_pickle=False)["object_poses_in_cam"]
    native = a.result / "aligned"
    exported = np.load(native / "object_poses.npz", allow_pickle=False)
    after = exported["object_poses_in_cam"]
    camera = np.load(native / "camera_data.npz", allow_pickle=False)
    local_ids = camera["prediction_frame_ids"]
    if not np.array_equal(local_ids, sorted(mapping)) or len(after) != len(local_ids):
        raise ValueError("Incomplete or mismatched native prediction frame coverage")
    if after.shape != before.shape or not np.isfinite(after).all():
        raise ValueError("Invalid optimizer pose array")
    mesh = trimesh.load(a.attempt / "seed_aligned/case_metric.obj", force="mesh", process=False)
    rgb_paths = sorted((a.attempt / "seq_native/rgb").glob("*.jpg"))
    if not rgb_paths:
        rgb_paths = sorted((a.attempt / "seq_native/rgb").glob("*.png"))
    mask_paths = sorted((a.attempt / "seq_native/mask/object").glob("*.png"))
    result = []
    images = []
    for i, index in enumerate(local_ids):
        source_frame = mapping[int(index)]
        angle = Rotation.from_matrix(before[i, :3, :3].T @ after[i, :3, :3]).magnitude()
        absolute = 1000 * np.linalg.norm(after[i, :3, 3] - before[i, :3, 3])
        seed_z_shift = log["anchor_initialization"][i]["common_pair_translation_m"][2]
        row = dict(source_frame=source_frame, seed_initialization_z_shift_mm=1000*seed_z_shift,
                   pose_translation_delta_mm=float(absolute), pose_rotation_delta_deg=float(np.rad2deg(angle)))
        rgb = cv2.imread(str(rgb_paths[i]))
        mask = cv2.imread(str(mask_paths[i]), cv2.IMREAD_GRAYSCALE) > 0
        panel = []
        # The frozen object-scale test uses one mesh and one source camera across both states.
        for name, pose in (("Stage 0 seed", before[i]), ("Native AGILE", after[i])):
            projected = rasterize(mesh, pose, intrinsic, mask.shape)
            IoU = float((mask & projected).sum() / (mask | projected).sum())
            row["after_iou" if name == "Native AGILE" else "seed_iou"] = IoU
            image = rgb.copy()
            for layer, color in [(mask, (40, 225, 75)), (projected, (40, 130, 250))]:
                contours, _ = cv2.findContours(layer.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, contours, -1, color, 3)
            cv2.putText(image, f"F{source_frame}  {name}  IoU {IoU:.3f}", (24, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (235, 235, 30), 3, cv2.LINE_AA)
            panel.append(cv2.resize(image, (960, 484), interpolation=cv2.INTER_AREA))
        images.append(np.hstack(panel))
        result.append(row)
    a.out.mkdir(parents=True, exist_ok=False)
    cv2.imwrite(str(a.out / "source_silhouette_ab.jpg"), np.vstack(images))
    report = dict(frames=result, object_scale=float(exported["object_scale"]),
                  scope="diagnostic source silhouette only; no evidence of physical holding or support")
    (a.out / "native_geometry_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
