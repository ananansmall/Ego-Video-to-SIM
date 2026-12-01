#!/usr/bin/env python3
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

repo = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
attempt = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf")
source = repo / "examples/egoexplore/ep5/contact-replay.qDMqST/ep5/refined"
baseline = repo / "examples/egoexplore/ep5/f509-runtime.Pn0YDH"
package = attempt / "package"
package.mkdir(parents=True, exist_ok=True)

for name in ("paired_targets.npz", "geometry.json", "case_metric.obj", "material.mtl", "material_0.png", "case_collision.obj"):
    path = source / name
    if path.is_file():
        shutil.copy2(path, package / name)

source_pair_sha = hashlib.sha256((source / "paired_targets.npz").read_bytes()).hexdigest()
names = ["paired_targets.npz", "geometry.json", "case_metric.obj", "material.mtl", "material_0.png"]
collision = package / "case_collision.obj"
if not collision.is_file():
    collision = package / "case_metric.obj"
else:
    names.append("case_collision.obj")
digest = hashlib.sha256()
for name in names:
    digest.update(name.encode())
    digest.update(hashlib.sha256((package / name).read_bytes()).digest())
package_sha = digest.hexdigest()

plan_src = repo / "examples/egoexplore/ep5/f509-torso-strict-radfix.local/ik/ik_plan.npz"
plan = np.load(plan_src)
if str(plan["package_sha256"]) != package_sha:
    raise ValueError(f"frozen IK plan/package mismatch: {plan['package_sha256']} != {package_sha}")
if not np.array_equal(plan["source_frames"], np.load(package / "paired_targets.npz")["src_frames"]):
    raise ValueError("frozen IK plan source frames do not match the copied pair")
(attempt / "plan").mkdir(exist_ok=True)
shutil.copy2(plan_src, attempt / "plan/ik_plan.npz")

runner_src = baseline / "runtime_replay.py"
runner_text = runner_src.read_text()
needle1 = "    planned_release=int(np.flatnonzero(targets['grip_states']>=5)[0])\n"
replace1 = needle1 + "    held_grip = targets['grip'][int(np.flatnonzero(frames == 426)[0])].copy()\n"
if runner_text.count(needle1) != 1:
    raise ValueError("could not uniquely add the F426 closed-grip anchor")
runner_text = runner_text.replace(needle1, replace1)
needle2 = "        if release_ok is not None:\n            gripper_target=np.maximum(gripper_target, np.full(2, .045))\n"
replace2 = needle2 + "        elif int(frames[i]) >= 426:\n            gripper_target = held_grip.copy()\n"
if runner_text.count(needle2) != 1:
    raise ValueError("could not uniquely freeze the held aperture")
runner_text = runner_text.replace(needle2, replace2)
needle3 = "    scene, robot, material = build_scene(supports, scene_meshes=scene_meshes)\n    if scene_asset is not None:\n"
replace3 = (
    "    scene, robot, material = build_scene(supports, scene_meshes=scene_meshes)\n"
    "    if scene_meshes is not None:\n"
    "        colors = {\n"
    "            'table': (.29, .32, .36, 1.),\n"
    "            'chair': (.026, .030, .041, 1.),\n"
    "            'oven_cavity': (.13, .17, .21, 1.),\n"
    "            'oven_door': (.30, .38, .46, 1.),\n"
    "        }\n"
    "        for name, color in colors.items():\n"
    "            visual = rg.sapienr.RenderMaterial()\n"
    "            visual.base_color = list(color)\n"
    "            visual.metallic = 0.\n"
    "            visual.roughness = .87\n"
    "            visual.specular = .12\n"
    "            builder = scene.create_actor_builder()\n"
    "            builder.add_visual_from_file(str(scene_meshes/f'{name}.obj'), material=visual)\n"
    "            builder.build_static(name=f'{name}_visual')\n"
    "    if scene_asset is not None:\n"
)
if runner_text.count(needle3) != 1:
    raise ValueError("could not uniquely add the render-only OBJ surfaces")
runner_text = runner_text.replace(needle3, replace3)
(attempt / "runtime_replay.py").write_text(runner_text)
shutil.copy2(baseline / "audit_ep5_control.py", attempt / "audit_ep5_control.py")
shutil.copy2(baseline / "combined_strict/event_audit.json", attempt / "baseline_event_audit.json")
shutil.copy2(baseline / "combined_strict/verdict.json", attempt / "baseline_verdict.json")

with np.load(package / "paired_targets.npz") as z:
    frames = z["src_frames"]
    pos_delta = np.linalg.norm(z["T_world_pad"][:, :3, 3] - z["T_world_pad_retarget"][:, :3, 3], axis=1) * 1000
    from scipy.spatial.transform import Rotation
    dR = np.swapaxes(z["T_world_pad_retarget"][:, :3, :3], 1, 2) @ z["T_world_pad"][:, :3, :3]
    ang_delta = np.degrees(Rotation.from_matrix(dR).magnitude())
    grip_index = int(np.flatnonzero(frames == 426)[0])
    held_grip = z["grip"][grip_index].tolist()
    geometry = json.loads((package / "geometry.json").read_text())
    source_info = {
        "source_pair": str(source),
        "source_pair_sha256": source_pair_sha,
        "copied_package_sha256": package_sha,
        "frozen_plan_source": str(plan_src),
        "frozen_plan_package_sha256": str(plan["package_sha256"]),
        "source_frames": [int(frames[0]), int(frames[-1])],
        "source_fps": float(z["video_fps"]),
        "physics_dt_s": 1 / 250,
        "target_geometry_unchanged": True,
        "object_trajectory_unchanged": True,
        "support_geometry": geometry["supports"],
        "base_route_start_se2": z["base_reference_se2"][0].tolist(),
        "raw_retarget_registration_status": "not validated against executed pad; report only as raw-to-calibrated pose offsets",
        "raw_to_calibrated_pose_offset_summary": {
            "translation_p50_mm": float(np.quantile(pos_delta, .50)),
            "translation_p95_mm": float(np.quantile(pos_delta, .95)),
            "translation_max_mm": float(pos_delta.max()),
            "orientation_p50_deg": float(np.quantile(ang_delta, .50)),
            "orientation_p95_deg": float(np.quantile(ang_delta, .95)),
            "orientation_max_deg": float(ang_delta.max()),
            "selected_source_frames": {
                str(f): {"translation_mm": float(pos_delta[int(f-frames[0])]),
                         "orientation_deg": float(ang_delta[int(f-frames[0])])}
                for f in (303, 412, 426, 459, 499, 520, 592, 600, 720)
            }
        },
        "held_grip_target": held_grip,
        "held_grip_source_frames": [426, 599],
        "release_source_frame": int(frames[np.flatnonzero(z["grip_states"] >= 5)[0]]),
        "hermite_control_window": [499, 520]
    }
(attempt / "experiment_metadata.json").write_text(json.dumps(source_info, indent=2) + "\n")
print(json.dumps({"attempt": str(attempt), "package_sha256": package_sha,
                  "plan_sha256": hashlib.sha256((attempt / "plan/ik_plan.npz").read_bytes()).hexdigest(),
                  "held_grip": held_grip, "source_frames": source_info["source_frames"]}, indent=2))

