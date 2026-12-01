import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
ATTEMPT = ROOT / "examples/chairbottle/chair-full-luna-20261116-route-b"
STAGE = ROOT / "examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5"
DEST = ATTEMPT / "package"
if DEST.exists():
    raise FileExistsError(DEST)
source_pkg = STAGE / "low-crouch/mobile-plan-paircorr3/package"
shutil.copytree(source_pkg, DEST)
with np.load(STAGE / "low-crouch/mobile-plan-paircorr3/ik/ik_plan.npz") as f:
    second_plan = {k: f[k] for k in f.files}
with np.load(STAGE / "low-crouch/wood_white_contact_anchored_376f_paircorr3.npz") as f:
    second = {k: f[k] for k in f.files}
with np.load(ROOT / "examples/chairbottle/stage5-contact-luna-high-20261112/r1-same-table-smoke/pkg-north-gated-retry/paired_targets.npz") as f:
    table = {k: f[k] for k in f.files}
with np.load(STAGE / "low-crouch/controller-next/../mobile-plan-paircorr3/ik/ik_plan.npz") as f:
    pass
with np.load(ROOT / "examples/chairbottle/stage5-contact-luna-high-20261112/r1-same-table-smoke/plan-north-gated/ik_plan.npz") as f:
    table_plan = {k: f[k] for k in f.files}

frames = np.arange(592, dtype=np.int32)
wood_i = int(np.flatnonzero(second["src_frames"] == 216)[0])
white_i = int(np.flatnonzero(second["src_frames"] == 591)[0])
wood_object = second["T_world_object"][wood_i].copy()
start_object = table["T_world_object"][0].copy()
table_pad = table["T_world_pad"].copy()
wood_pad_at_regrasp = second["T_world_pad"][wood_i].copy()
second_pad = second["T_world_pad"]
second_obj = second["T_world_object"]
first_pair = np.linalg.inv(table_pad[36]) @ table["T_world_object"][36]
pad_from_obj = np.linalg.inv(first_pair)

Tobj = np.repeat(start_object[None], 592, axis=0)
Tpad = np.repeat(table_pad[36][None], 592, axis=0)
grip = np.full((592, 2), 0.045, dtype=float)
states = np.zeros(592, dtype=np.int32)

def smooth(u):
    u = np.clip(np.asarray(u, dtype=float), 0., 1.)
    return u**3 * (10. + u * (-15. + 6. * u))

def interp_pose(a, b, u):
    out = np.eye(4)
    out[:3, 3] = (1. - u) * a[:3, 3] + u * b[:3, 3]
    rots = Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]]))
    out[:3, :3] = Slerp([0., 1.], rots)([u]).as_matrix()[0]
    return out

# Keep the measured F0 table approach, close within F24–36, and hold the same
# pad/object pose until the source's visible lift-by-F42 boundary.
for f in range(36):
    Tpad[f] = table_pad[f]
Tpad[36:42] = table_pad[36]
grip[:24] = 0.045
for f in range(24, 37):
    u = smooth((f - 24) / 12.)
    grip[f] = 0.045 + (0.00412162162162162 - 0.045) * u
grip[37:156] = 0.00412162162162162
states[:24] = 0
states[24:37] = 1
states[37:156] = 3

# Keep the initial grip transform fixed. Ramp the tabletop lift from F37 to F42,
# then interpolate the complete object pose to the verified F198 wood anchor.
for f in range(37, 43):
    lift = smooth((f - 36.) / 6.)
    Tobj[f] = start_object.copy()
    Tobj[f, 2, 3] += 0.060 * lift
    Tpad[f] = Tobj[f] @ pad_from_obj
lifted_start = start_object.copy()
lifted_start[2, 3] += 0.060
for f in range(42, 151):
    u = smooth((f - 42.) / (150. - 42.))
    Tobj[f] = interp_pose(lifted_start, wood_object, u)
    Tobj[f, 2, 3] += 0.080 * np.sin(np.pi * u)
    Tpad[f] = Tobj[f] @ pad_from_obj
Tobj[151:216] = wood_object
for f in range(151, 169):
    Tpad[f] = wood_object @ pad_from_obj

# Release only in the reviewed wood window, then retreat and return to the same
# physically retained wood-seat object for the reviewed regrasp window.
for f in range(156, 169):
    grip[f] = 0.045
states[156:169] = 4
far_pad = wood_object.copy()
far_pad[:3, 3] += [0.0, -0.28, 0.18]
for f in range(169, 193):
    u = smooth((f - 168.) / 24.)
    Tpad[f] = interp_pose(Tpad[168], far_pad, u)
grip[169:222] = 0.045
states[169:222] = 0
Tpad[193:205] = far_pad
for f in range(205, 217):
    u = smooth((f - 204.) / 12.)
    Tpad[f] = interp_pose(far_pad, wood_pad_at_regrasp, u)
for f in range(216, 592):
    i = f - 216
    Tpad[f] = second_pad[i]
    Tobj[f] = second_obj[i]
    grip[f] = second["grip"][i]
    states[f] = second["grip_states"][i]
# Explicitly preserve the source regrasp and final white release events.
states[222:229] = 2
states[229:570] = 3
states[570:] = 5

route = np.zeros((592, 3), dtype=float)
table_base = np.asarray(table_plan["base_se2"][0], dtype=float)
wood_base = np.asarray(second["base_reference_se2"][0], dtype=float)
route[:42] = table_base
delta_yaw = (wood_base[2] - table_base[2] + np.pi) % (2 * np.pi) - np.pi
# Clear the wood chair on its east side, move south to the proven stance lane,
# then approach the verified wood base station from south.
east_lane = np.array([table_base[0] + 0.02, table_base[1], table_base[2]])
south_lane = east_lane.copy()
south_lane[1] = 0.25
for f in range(42, 49):
    u = (f - 42.) / 6.
    route[f] = table_base + u * (east_lane - table_base)
for f in range(49, 97):
    u = (f - 48.) / 48.
    route[f, :2] = south_lane[:2]
    route[f, 1] = table_base[1] + u * (south_lane[1] - table_base[1])
    route[f, 2] = table_base[2]
for f in range(97, 151):
    u = (f - 96.) / 54.
    route[f, :2] = south_lane[:2] + u * (wood_base[:2] - south_lane[:2])
    route[f, 2] = table_base[2] + u * delta_yaw
route[151:216] = wood_base
route[216:] = second["base_reference_se2"]

# The route is deliberately source-indexed and respects the runner's per-frame
# translation budget; fail here rather than have the planner silently repair it.
max_axis = float(np.max(np.abs(np.diff(route[:, :2], axis=0)), initial=0.))
if max_axis > 0.025 / np.sqrt(2.) + 1e-9:
    raise ValueError(f"base reference exceeds per-frame axis budget: {max_axis}")
targets = dict(
    src_frames=frames,
    video_fps=np.asarray(30.),
    grip=grip,
    grip_states=states,
    T_world_pad=Tpad,
    T_pad_object=np.linalg.inv(Tpad) @ Tobj,
    T_world_object=Tobj,
    T_world_gripper=Tpad,
    T_gripper_object=np.linalg.inv(Tpad) @ Tobj,
    base_reference_se2=route,
)
np.savez_compressed(DEST / "paired_targets.npz", **targets)
meta = json.loads((DEST / "geometry.json").read_text())
meta["source_range"] = [0, 591]
meta["instruction"] = "Contact-anchored diagnostic: desk to wooden chair, physical regrasp, then white chair."
meta["source_registration"] = "contact-anchored diagnostic; source camera registration not verified"
meta["contact_refinement"]["grasp_window"] = [24, 36]
meta["contact_refinement"]["stationary_on_table_through_frame"] = 41
meta["mobile_release"]["seat_frame"] = 567
meta["mobile_release"]["scene_asset"] = str(DEST / "scene_assets")
meta["multi_release_events"] = [
    {"event_id": "wood_drop", "source_window": [156, 168], "request_frame": 156,
     "seat_frame_source": 198, "support_actor_id": "table", "object_actor_id": "case",
     "source_actor_id": "plastic bottle_inst0"},
    {"event_id": "wood_regrasp", "source_window": [222, 228],
     "support_actor_id": "table", "object_actor_id": "case",
     "source_actor_id": "plastic bottle_inst0"},
    {"event_id": "white_drop", "source_window": [570, 576], "request_frame": 570,
     "support_actor_id": "chair", "object_actor_id": "case",
     "source_actor_id": "plastic bottle_inst0"},
]
meta["ik_initial_arm_seed_rad"] = table_plan["arm_joint_targets"][0].tolist()
meta["base_reference_xy_tolerance_m"] = 0.02
meta["base_reference_yaw_tolerance_deg"] = 5.0
case_vertices = np.loadtxt([line[2:] for line in (DEST / "case_collision.obj").read_text().splitlines()
                            if line.startswith("v ")], usecols=(0, 1, 2))
desk_z = meta["supports"]["desk"]["center"][2]
white_z = meta["supports"]["chair"]["center"][2]
meta["initial_case_bottom_above_table_mm"] = float((np.min(case_vertices @ Tobj[0, 2, :3] + Tobj[0, 2, 3]) - desk_z) * 1000)
meta["final_case_bottom_above_chair_mm"] = float((np.min(case_vertices @ Tobj[-1, 2, :3] + Tobj[-1, 2, 3]) - white_z) * 1000)
meta["full_sequence_target_sha256"] = hashlib.sha256((DEST / "paired_targets.npz").read_bytes()).hexdigest()
(DEST / "geometry.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps({
    "package": str(DEST), "frames": len(frames), "source_range": [0, 591],
    "start_object_m": Tobj[0, :3, 3].tolist(),
    "wood_object_m": Tobj[150, :3, 3].tolist(),
    "white_object_m": Tobj[-1, :3, 3].tolist(),
    "table_base": table_base.tolist(), "wood_base": wood_base.tolist(),
    "max_base_axis_step_mm": max_axis * 1000.,
    "torso_pitch_limit_deg": meta["torso_pitch_limit_deg"],
    "initial_case_bottom_above_table_mm": meta["initial_case_bottom_above_table_mm"],
    "final_case_bottom_above_chair_mm": meta["final_case_bottom_above_chair_mm"],
    "events": meta["multi_release_events"],
    "target_sha256": meta["full_sequence_target_sha256"],
}, indent=2))