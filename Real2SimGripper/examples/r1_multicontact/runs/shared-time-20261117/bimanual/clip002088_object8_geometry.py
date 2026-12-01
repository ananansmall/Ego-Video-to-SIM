import json, os, sys, tarfile
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/shared-time-20261117/bimanual"
CLIP = "/cto_studio/linzhengan/dataset/hot3d/train_aria/clip-002088.tar"
MODEL_PATH = ROOT + "/assets/object_models_eval/obj_000008.glb"
MANO_DIR = "/cto_studio/linzhengan/mano_ws/GENMO/work/hot3d_full_batch_20261103/native_mano_models"
OFFICIAL = "/cto_studio/linzhengan/dataset/hot3d/official_code/hot3d_toolkit/hot3d"
sys.path.insert(0, OFFICIAL)
from data_loaders.mano_layer import MANOHandModel

np.random.seed(2088)
mano = MANOHandModel(MANO_DIR)
loaded = trimesh.load_mesh(MODEL_PATH, process=True, merge_primitives=True, skip_materials=True)
obj_mesh = loaded.dump(concatenate=True) if hasattr(loaded, "dump") else loaded
obj_local, _ = trimesh.sample.sample_surface(obj_mesh, 80000)

with tarfile.open(CLIP) as tar:
    shape = torch.tensor(json.load(tar.extractfile("__hand_shapes.json__"))["mano"], dtype=torch.float32)
    frames = []
    for frame in range(20):
        key = f"{frame:06d}"
        hands = json.load(tar.extractfile(f"{key}.hands.json"))
        objects = json.load(tar.extractfile(f"{key}.objects.json"))
        info = json.load(tar.extractfile(f"{key}.info.json"))
        instance = next((inst for rows in objects.values() for inst in rows if int(inst["object_bop_id"]) == 8), None)
        if instance is None:
            continue
        assert str(instance["object_uid"]) == "117658302265452"
        assert instance.get("masks_amodal")
        assert hands["left"].get("visibilities_modeled") and hands["right"].get("visibilities_modeled")
        q = instance["T_world_from_object"]["quaternion_wxyz"]
        t = np.asarray(instance["T_world_from_object"]["translation_xyz"], dtype=float)
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        obj_world = obj_local @ R.T + t
        obj_tree = cKDTree(obj_world)
        dists = {}
        hand_world = {}
        for side in ("left", "right"):
            p = hands[side]["mano_pose"]
            pose = torch.tensor(p["thetas"], dtype=torch.float32)
            wrist = torch.tensor(p["wrist_xform"], dtype=torch.float32)
            is_right = torch.tensor([side == "right"], dtype=torch.bool)
            verts, _ = mano.forward_kinematics(shape, pose, wrist, is_right)
            verts = verts.detach().cpu().numpy()
            hand_world[side] = verts
            side_layer = mano.mano_layer_right if side == "right" else mano.mano_layer_left
            faces = np.asarray(side_layer.faces)
            hand_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            hand_samples, _ = trimesh.sample.sample_surface(hand_mesh, 5000)
            # Symmetric sampled-surface estimate in meters; unsigned and approximate.
            h_to_o = obj_tree.query(verts, k=1, workers=1)[0].min()
            hsurf_to_o = obj_tree.query(hand_samples, k=1, workers=1)[0].min()
            o_to_h = cKDTree(verts).query(obj_world, k=1, workers=1)[0].min()
            dists[side] = float(min(h_to_o, hsurf_to_o, o_to_h))
        f = {"frame": frame, "timestamp_ns": info["ref_timestamp_ns"], "object_id": 8, "object_name": instance["object_name"],
             "object_uid": instance["object_uid"], "left_distance_m": dists["left"], "right_distance_m": dists["right"],
             "shared_max_distance_m": max(dists.values()), "object_visible_streams": sorted(instance.get("visibilities_modeled", {}).keys()),
             "object_mask_streams": sorted(instance.get("masks_amodal", {}).keys()),
             "object_visibilities_modeled": instance.get("visibilities_modeled", {}),
             "left_visible_streams": sorted(hands["left"].get("visibilities_modeled", {}).keys()), "right_visible_streams": sorted(hands["right"].get("visibilities_modeled", {}).keys()),
             "left_visibilities_modeled": hands["left"].get("visibilities_modeled", {}), "right_visibilities_modeled": hands["right"].get("visibilities_modeled", {}),
             "left_box_streams": sorted(hands["left"].get("boxes_amodal", {}).keys()), "right_box_streams": sorted(hands["right"].get("boxes_amodal", {}).keys())}
        frames.append(f)
    thresholds = [0.005, 0.01, 0.015]
    windows = []
    for threshold in thresholds:
        hits = [r["frame"] for r in frames if r["shared_max_distance_m"] <= threshold]
        if hits:
            start = prev = hits[0]
            for f in hits[1:]:
                if f != prev + 1:
                    windows.append({"threshold_m": threshold, "start_frame": start, "end_frame": prev, "frames": prev-start+1})
                    start = f
                prev = f
            windows.append({"threshold_m": threshold, "start_frame": start, "end_frame": prev, "frames": prev-start+1})
    result = {"clip": "clip-002088", "sequence_id": json.load(tar.extractfile("000000.info.json"))["sequence_id"],
              "source_tar": CLIP, "source_tar_sha256": "3beb3b6892b9735d81ea68fa468abf575bbfbea99873d7f22c637e0c4b9a31e5", "object_model": MODEL_PATH,
              "decoder": "HOT3D official data_loaders.mano_layer.MANOHandModel.forward_kinematics",
              "hand_pose_fields": "mano_pose.thetas + wrist_xform with shared __hand_shapes.json__.mano",
              "object_transform": "T_world_from_object quaternion_wxyz/translation_xyz via scipy Rotation (same convention as official vis_clips.py)",
              "distance_method": "symmetric nearest-distance estimate from MANO vertices + 5k sampled MANO surface points to 80k sampled object surface points in world coordinates; unsigned, approximate; no rtree installed",
              "frames": frames, "continuous_windows": windows,
              "dataset_contact_label": "No explicit hand-object contact field in the source JSON; geometry is independent proximity evidence, not a contact label."}
    with open(ROOT + "/clip002088_object8_geometry.json", "w") as f: json.dump(result, f, indent=2)
    import csv
    with open(ROOT + "/clip002088_object8_geometry.csv", "w", newline="") as f:
        w=csv.writer(f); w.writerow(["frame","timestamp_ns","left_distance_m","right_distance_m","shared_max_distance_m","object_visible_streams","left_visible_streams","right_visible_streams"])
        for r in frames: w.writerow([r["frame"],r["timestamp_ns"],r["left_distance_m"],r["right_distance_m"],r["shared_max_distance_m"],";".join(r["object_visible_streams"]),";".join(r["left_visible_streams"]),";".join(r["right_visible_streams"])])
    ranked = sorted(frames, key=lambda r:r["shared_max_distance_m"])
    print(json.dumps({"frames": len(frames), "best": ranked[:8], "windows": windows}, indent=2))
