"""Compare a metric object mesh with original HOT3D Aria amodal boxes in the native RGB frame."""
import argparse
import csv
import json
import tarfile
from pathlib import Path

import numpy as np
import trimesh
from projectaria_tools.core import calibration
from projectaria_tools.core.sophus import SE3
from scipy.spatial.transform import Rotation


def transform(record):
    rotation = Rotation.from_quat(np.asarray(record["quaternion_wxyz"])[[1, 2, 3, 0]])
    return rotation.as_matrix(), np.asarray(record["translation_xyz"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clip", type=Path)
    ap.add_argument("mesh", type=Path)
    ap.add_argument("uid")
    ap.add_argument("output", type=Path)
    ap.add_argument("--stream", default="214-1")
    args = ap.parse_args()
    mesh = trimesh.load(args.mesh, force="mesh", process=False)
    vertices = np.unique(mesh.vertices, axis=0)
    scores = []
    with tarfile.open(args.clip) as tar, args.output.open("x", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["source_frame", "status", "box_iou", "box_center_error_px",
                       *[f"{name}_{coord}" for name in ("official", "mesh")
                         for coord in ("xmin", "ymin", "xmax", "ymax")]])
        for filename in sorted(n for n in tar.getnames() if n.endswith(".objects.json")):
            key = filename.split(".")[0]
            objects = json.load(tar.extractfile(filename))
            matches = [obj for group in objects.values() for obj in group if str(obj["object_uid"]) == args.uid]
            if len(matches)>1:
                raise ValueError(f"Non-unique object UID at {key}")
            if not matches or args.stream not in matches[0].get("boxes_amodal", {}):
                rows.writerow([key, "no_object_box", "", ""])
                continue
            obj = matches[0]
            record = json.load(tar.extractfile(key+".cameras.json"))[args.stream]
            cam = record["calibration"]
            if cam["projection_model_type"] != "CameraModelType.FISHEYE624":
                raise ValueError(f"Unsupported camera calibration at {key}")
            # Points are transformed to camera coordinates below; project_no_checks takes camera-frame points.
            camera = calibration.CameraCalibration(cam["label"], calibration.FISHEYE624,
                cam["projection_params"], SE3(), cam["image_width"], cam["image_height"],
                None, cam["max_solid_angle"], cam.get("serial_number", ""))
            ro, to = transform(obj["T_world_from_object"])
            rc, tc = transform(record["T_world_from_camera"])
            eye = (vertices@ro.T + to-tc)@rc
            if np.min(eye[:, 2]) <= 0.:
                rows.writerow([key, "crosses_camera_plane", "", ""])
                continue
            uv = np.array([camera.project_no_checks(point) for point in eye])
            model = np.r_[uv.min(axis=0), uv.max(axis=0)]
            truth = np.asarray(obj["boxes_amodal"][args.stream], float)
            area = lambda box: np.maximum(0., box[2:]-box[:2]).prod()
            inter = area(np.r_[np.maximum(model[:2], truth[:2]), np.minimum(model[2:], truth[2:])])
            union = area(truth)+area(model)-inter
            if not np.isfinite(model).all() or union <= 0.:
                raise ValueError(f"Invalid projection or box at {key}")
            iou = inter/union
            center = np.linalg.norm((model[:2]+model[2:]-truth[:2]-truth[2:])/2)
            rows.writerow([key, "measured", iou, center, *truth, *model])
            scores.append([iou, center])
    if not scores:
        raise ValueError("No comparable frames")
    iou, center = np.array(scores).T
    print(json.dumps(dict(frames=len(iou), box_iou_median=float(np.median(iou)),
                          box_iou_p05=float(np.quantile(iou,.05)),
                          box_center_error_p95_px=float(np.quantile(center,.95)))))


if __name__ == "__main__":
    main()
