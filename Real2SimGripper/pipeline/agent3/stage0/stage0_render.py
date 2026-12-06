"""Unified source-indexed kinematic Stage 0 replay for R1.

Consumes a stage0_trace.npz (schema owned by scripts/stage0_trace.py) plus the
sample scene (RAS point cloud or same-video GLB scene asset) and renders the
frozen original retarget: left source video, right four world views, and an
independent wrist MP4.  Draws the original-retarget pad trajectory and the
independent object trajectory in every view, and marks original observation,
gap-filled rows and unavailable segments on both the trajectories and the
per-timeline status strips.
"""
import argparse
import csv
from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation
import sapien.core as sapien

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "pipeline/shared"), str(ROOT / "pipeline/agent3/stage0"), str(ROOT / "pipeline/agent3/stage2")]
from cb_large_range_sim import _build_scene, bp, lrt, rg
from stage0_trace import validate_trace
from stage0_trace import sha256

STATUS_COLORS = {  # display RGB; the canvas array is RGB for imageio
    "observed": (80, 220, 80), "filled": (255, 160, 60), "unavailable": (230, 80, 80),
    "pad_tail": (255, 255, 255), "object": (60, 200, 230),
}

def _bgr(color):
    """The canvas arrays are RGB for imageio; pass display-RGB through unchanged."""
    return color

def pose(T):
    return sapien.Pose(p=T[:3, 3], q=Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]])

def base_pose(x, y, yaw):
    return sapien.Pose(p=[x, y, 0.0], q=[np.cos(yaw/2), 0.0, 0.0, np.sin(yaw/2)])

def load_trace(trace_path):
    with np.load(trace_path, allow_pickle=False) as z:
        t = {k: z[k] for k in z.files}
    return validate_trace(t)

def load_points(cloud_path):
    with np.load(cloud_path, allow_pickle=False) as z:
        xyz = np.asarray(z["xyz"], np.float32); rgb = np.asarray(z["rgb"])
    if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape or not np.isfinite(xyz).all():
        raise ValueError("scene point cloud needs finite xyz and matching rgb arrays")
    rgb = np.asarray(rgb, np.float32)
    if rgb.max(initial=0) > 1: rgb /= 255.0
    return xyz, rgb

def add_point_cloud(scene, xyz, rgb):
    cloud = sapien.render.RenderPointCloudComponent()
    cloud.set_vertices(np.ascontiguousarray(xyz, dtype=np.float32))
    colors = np.column_stack((rgb, np.ones(len(rgb), np.float32)))
    cloud.set_attribute("color", np.ascontiguousarray(colors, dtype=np.float32))
    cloud.set_attribute("scale", np.full((len(xyz), 1), 0.0225, np.float32))
    entity = sapien.Entity()
    entity.set_name("ras_scene_points")
    entity.add_component(cloud)
    scene.add_entity(entity)
    return cloud

def build_world(scene, args, xyz, rgb):
    """Point cloud and/or GLB scene asset plus the calibrated support boxes."""
    cloud = add_point_cloud(scene, xyz, rgb) if xyz is not None else None
    supports = {}
    geometry_path = Path(args.geometry) if args.geometry else None
    glb = None
    if geometry_path:
        geometry = json.loads(geometry_path.read_text())
        supports = {k: geometry["supports"][k] for k in (args.support_names or geometry["supports"])}
        if geometry.get("scene_visual"):
            glb = geometry_path.parent / geometry["scene_visual"]
    for name, data in supports.items():
        if "visual_mesh" in data or "collision_mesh" in data:
            if glb is None and not args.scene_asset_dir:
                builder = scene.create_actor_builder()
                builder.add_visual_from_file(str(geometry_path.parent /
                    (data["visual_mesh"] if "visual_mesh" in data else data["collision_mesh"])))
                builder.build_static(name=name)
            continue
        height = float(geometry.get("support_height_m", .045))
        center = np.array(data["center"]) - [0, 0, height / 2]
        quat = Rotation.from_euler("z", data.get("yaw", 0.)).as_quat()[[3, 0, 1, 2]]
        color = (.82, .83, .82) if name == "table" else (.31, .32, .33)
        rg.create_box(scene, sapien.Pose(p=center, q=quat),
                      [*data["half_extents"], height / 2], color=color, name=name, is_static=True)
    if args.scene_asset_dir:
        glb = Path(args.scene_asset_dir) / "video_scene.glb"
        if not glb.is_file():
            glb = Path(args.scene_asset_dir) / "final_scene_world.glb"
        if not glb.is_file():
            raise ValueError(f"no video_scene.glb or final_scene_world.glb in {args.scene_asset_dir}")
    if glb is not None:
        builder = scene.create_actor_builder()
        builder.add_visual_from_file(str(glb))
        builder.build_static(name="same_video_scene")
        for entity in scene.entities:
            if entity.name in supports:
                for component in entity.components:
                    if hasattr(component, "visibility"):
                        component.visibility = 0.
    return cloud, supports

def add_object(scene, path, texture=None):
    builder = scene.create_actor_builder()
    material = rg._textured_render_material(str(texture)) if texture else None
    builder.add_visual_from_file(str(path), material=material)
    return builder.build_kinematic(name="stage0_object")

def hide_object(actor, visible):
    for component in actor.get_components():
        if hasattr(component, "visibility"):
            component.visibility = 1.0 if visible else 0.0

def frame_rgb(cap, frame_id, current):
    while current[0] <= frame_id:
        ok, bgr = cap.read()
        if not ok: raise RuntimeError(f"source video ended before frame {frame_id}")
        selected = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if current[0] == frame_id else None
        current[0] += 1
        if selected is not None: return selected
    raise ValueError(f"requested source frame {frame_id} was skipped")

def camera(scene, name, target, eye, width=480, height=360, fov=55):
    cam = scene.add_camera(name, width, height, np.deg2rad(fov), 0.02, 100.0)
    cam.entity.set_pose(rg.look_at_pose(eye, target))
    return cam

def project(cam, points):
    """Project world points with the OpenCV-style intrinsic/extrinsic matrices."""
    extr = cam.get_extrinsic_matrix(); intr = cam.get_intrinsic_matrix()
    hom = np.column_stack((points, np.ones(len(points)))).T
    cam_pts = extr @ hom
    z = cam_pts[2]
    pix = intr @ cam_pts
    uv = pix[:2] / np.maximum(pix[2], 1e-9)
    inside = (z > 1e-6) & (uv[0] >= 0) & (uv[0] < cam.get_width() - 1) \
        & (uv[1] >= 0) & (uv[1] < cam.get_height() - 1)
    return uv.T, inside

def check_projection(cam, eye, target):
    """A point along the optical axis must project to the calibrated principal point."""
    forward = (np.asarray(target, float) - np.asarray(eye, float))
    forward /= np.linalg.norm(forward)
    uv, _ = project(cam, [np.asarray(eye, float) + .2 * forward])
    principal = cam.get_intrinsic_matrix()[:2, 2]
    if not np.allclose(uv[0], principal, atol=0.1, rtol=0.):
        raise ValueError(f"camera {cam.entity.name}: projection convention probe failed at {uv[0]}")

def draw_trajectory(img, cam, pts_world, status, tail=30, color=None):
    """Polyline coloured by per-row observation status, with a white tail and head."""
    if len(pts_world) < 2: return img
    uv, inside = project(cam, pts_world)
    inside &= np.asarray(status) != "unavailable"
    for i in range(len(pts_world) - 1):
        if not (inside[i] and inside[i + 1]): continue
        ink = color or _bgr(STATUS_COLORS["pad_tail"] if status[i] == "pad" else STATUS_COLORS[status[i]])
        thick = 2 if i >= len(pts_world) - tail else 1
        cv2.line(img, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[i + 1]).astype(int)),
                 ink, thick, cv2.LINE_AA)
    head = uv[-1]
    if inside[-1]:
        cv2.circle(img, tuple(np.round(head).astype(int)), 4, color or (255, 255, 255), -1, cv2.LINE_AA)
    return img

def draw_status_strip(img, timeline_flags, current, x0=8, y0=318, height=9):
    """Observation strips over the full timeline: row 0 hand, row 1 object,
    row 2 (bimanual) left hand when present."""
    n = len(timeline_flags["hand"])
    width = img.shape[1] - x0 - 8
    rows = ("hand", "object") + (("hand_left",) if "hand_left" in timeline_flags else ())
    labels = {"hand": "HAND", "object": " OBJ", "hand_left": "HANDL"}
    for row, key in enumerate(rows):
        flags = timeline_flags[key]  # per-row char: o/f/u
        y = y0 + row * (height + 4)
        cv2.putText(img, labels[key], (x0 - 6, y + height),
                    cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1, cv2.LINE_AA)
        for i, state in enumerate(flags):
            color = _bgr(STATUS_COLORS["observed" if state == "o" else "filled" if state == "f" else "unavailable"])
            xa = x0 + int(i * width / n); xb = x0 + int((i + 1) * width / n)
            cv2.rectangle(img, (xa, y), (max(xb, xa + 1), y + height), color, -1)
        cx = x0 + int(current * width / n)
        cv2.rectangle(img, (cx - 1, y - 2), (cx + 1, y + height + 2), (255, 255, 255), -1)
    return img

def label(img, text, xy=(12, 28), scale=.7):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img

def tile_label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 38), (24, 24, 24), -1)
    return label(img, text, (12, 27), .55)

def build_joint_indices(robot):
    names = {j.get_name(): i for i, j in enumerate(robot.get_active_joints())}
    arm = [names[f"right_arm_joint{i}"] for i in range(1, 7)]
    torso = [names[f"torso_joint{i}"] for i in range(1, 5)]
    fingers = [names[f"right_gripper_finger_joint{i}"] for i in (1, 2)]
    left = [names[f"left_arm_joint{i}"] for i in range(1, 7)]
    return arm, torso, fingers, left

def solve_arm(robot, selected, target, seed, neutral, limits):
    def candidate(initial):
        q = bp.limit_aware_resolve(robot, "right", selected, initial, limits[:, 0], limits[:, 1],
                                   w_pos=20., w_ori=1., target=target, seed=initial)
        p, R = bp._gripper_pad_fk(robot, "right", selected, q)
        pos_m = float(np.linalg.norm(p - target[0]))
        angle_rad = float(np.arccos(np.clip((np.trace(target[1].T @ R) - 1) / 2, -1, 1)))
        score = pos_m + .022 * angle_rad + .005 * float(np.linalg.norm(q - seed))
        return q, pos_m, angle_rad, score
    result = candidate(seed)
    source = "sequential"
    if result[1] > .030 or result[2] > .5:
        fallback = candidate(neutral)
        if fallback[3] < result[3]:
            result = fallback
            source = "neutral_fallback"
    return (*result[:3], source)

def solve_facing_preflight(robot, selected, limits, route, pads, seed, neutral, supports, support_height,
                           left_targets=None, camera_reference=None, use_bimanual_pose_budget=False):
    """Keep the route XY, turn the base with the task, and prefer a neutral torso.

    With ``left_targets`` (list of (p, R) or None per row), the opposite-hand goals
    are co-solved through solve_wbc_track's secondary_tgt contract (the same
    dual-arm whole-body IK the executor uses); ``selected``/``limits`` must then
    include both arms and the returned arm block carries both arms."""
    sys.path.insert(0, str(ROOT / "pipeline/agent3/stage2"))
    from contact_replay_policy import body_support_clearance

    robot.set_root_pose(base_pose(*route[0]))
    q = robot.get_qpos()
    q[selected] = neutral
    robot.set_qpos(q)
    forward = robot.find_link_by_name("zed_link").get_entity_pose().to_transformation_matrix()[:3, 2]
    neutral_yaw = np.arctan2(forward[1], forward[0]) - route[0, 2]
    neutral_pitch = np.arctan2(forward[2], np.linalg.norm(forward[:2]))
    direction = pads[:, :2, 3] - route[:, :2]
    gaze_yaw = np.unwrap(np.where(np.linalg.norm(direction, axis=1) > 1e-4,
                                 np.arctan2(direction[:, 1], direction[:, 0]),
                                 route[:, 2] + neutral_yaw))
    head_ref = np.full((len(route), 5), np.nan)
    head_ref[:, 0], head_ref[:, 1] = gaze_yaw, neutral_pitch
    if camera_reference is not None:
        rows = np.isfinite(camera_reference[:, 0])
        head_ref[rows] = camera_reference[rows]
    clearance = body_support_clearance(robot, supports, support_height) if supports else None
    # Rate-limit the facing reference itself. An incompatible archived yaw can
    # otherwise anchor a backward-facing branch before the hand fit begins.
    yaw_reference = head_ref[:, 0] - neutral_yaw
    yaw_step = np.radians(3.)
    for k in range(1, len(yaw_reference)):
        delta = yaw_reference[k] - yaw_reference[k-1]
        delta = np.arctan2(np.sin(delta), np.cos(delta))
        yaw_reference[k] = yaw_reference[k-1] + np.clip(delta, -yaw_step, yaw_step)
    # Give a 30 mm miss and a 12 degree miss the same cost unit.
    orientation_weight = 42. * .030 / np.deg2rad(12.) if use_bimanual_pose_budget else 2.
    base, arm, _, _ = lrt.solve_wbc_track(
        robot, "right", selected, limits, route[:, 0], route[:, 1],
        list(zip(pads[:, :3, 3], pads[:, :3, :3])), pads[:, :3, 3],
        base_pose, bp._gripper_pad_fk, ref_yaw=yaw_reference,
        initial_seed=np.r_[0., 0., 0., seed],
        base_range=1e-8, yaw_max=np.pi, n_local=0, n_rand=0, max_nfev=70, escape_n=0,
        optimize_continuity=True, w_pos=42., w_ori=orientation_weight, w_base=.4, w_yaw=.15,
        w_cont=.35, w_bcont=1., w_posture=.15, q_neutral=neutral,
        acceleration_weight=.3, base_step_max=.025, yaw_step_max=3., joint_step_max=10.,
        torso_pitch=np.radians([12., 16., 18.]), torso_soft_env=True,
        torso_soft_tilt_weight=2., torso_swing_weight=1., torso_yaw_weight=1.,
        head_reference=head_ref, body_clearance=clearance, secondary_tgt=left_targets)
    return base, arm, head_ref, clearance


def solve_preview_track(robot, selected, limits, base_reference, goals, neutral):
    """Use the backward pass to seed the initial stance of the forward pass."""
    def solve(base, target, seed):
        return lrt.solve_wbc_track(
            robot, "right", selected, limits, base[:, 0], base[:, 1],
            list(zip(target[:, :3, 3], target[:, :3, :3])), target[:, :3, 3],
            base_pose, bp._gripper_pad_fk, ref_yaw=np.unwrap(base[:, 2]),
            initial_seed=seed, base_range=.70, yaw_max=1., n_local=1, n_rand=3,
            max_nfev=90, escape_n=0, optimize_continuity=True,
            w_pos=20., w_ori=4., w_base=.4, w_yaw=.15, w_cont=.35, w_bcont=1.,
            acceleration_weight=.3, base_step_max=.025, yaw_step_max=3., joint_step_max=10.)

    initial_seed = np.r_[np.zeros(3), neutral]
    reverse_base, reverse_arm, _, _ = solve(base_reference[::-1], goals[::-1], initial_seed)
    # The heading can differ by 2π after unwrapping the reversed timeline.
    stance_offset = reverse_base[-1] - base_reference[0]
    stance_offset[2] = np.arctan2(np.sin(stance_offset[2]), np.cos(stance_offset[2]))
    base, arm, _, _ = solve(base_reference, goals, np.r_[stance_offset, reverse_arm[-1]])
    return base, arm


def package_trace(pair, reference, preview):
    """Build a render-only trace from the candidate on its source-frame axis."""
    frames = pair["src_frames"]
    n = len(frames)
    if reference is not None:
        rows = np.searchsorted(reference["src_frames"], frames)
        if np.any(rows >= len(reference["src_frames"])) or not np.array_equal(reference["src_frames"][rows], frames):
            raise ValueError("Candidate frames are not covered by the frozen reference")
    trace = {key: pair[key].copy() for key in ("src_frames", "video_fps", "T_world_pad", "T_world_object", "grip")}
    trace["playback_fps"] = float(reference["playback_fps"] if reference is not None else pair["video_fps"])
    if "base_reference_se2" in pair:
        trace["base_se2"] = pair["base_reference_se2"]
    elif reference is not None:
        trace["base_se2"] = reference["base_se2"][rows]
    else:
        raise ValueError("R1 input preview requires base_reference_se2")
    defaults = {"hand_observed": False, "object_observed": False, "object_unavailable": False}
    for key, value in defaults.items():
        trace[key] = (reference[key][rows] if reference is not None else
                      pair[key] if key in pair else np.full(n, value))
    trace["object_visible"] = ~trace["object_unavailable"]
    if "contact_blend" in pair and not preview:
        trace["display_contact_blend"] = pair["contact_blend"]
    return validate_trace(trace)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", type=Path, help="frozen Stage 0 trace")
    ap.add_argument("--package", type=Path, help="R1 pair and geometry for the same source")
    ap.add_argument("--stage", type=int, choices=(0, 1), default=0)
    ap.add_argument("--whole-body", action="store_true", help="Solve base and arm jointly in the kinematic preview")
    ap.add_argument("--bimanual-pose-budget", action="store_true",
                    help="Balance whole-body preflight wrist position and rotation by the bimanual fit budget")
    ap.add_argument("--prepare-first-visible-left", action="store_true",
                    help="Use the first visible left pose as a planning cue before observation starts")
    ap.add_argument("--ik-preflight", action="store_true",
                    help="Stage 0.0: fixed planned route, bounded previous-frame IK; render without physics")
    ap.add_argument("--precomputed-ik", type=Path,
                    help="Render saved whole-body preflight joints bound to this pair and trace")
    ap.add_argument("--plan-camera-stance", action="store_true",
                    help="Preview a camera-side stance in registered world coordinates")
    ap.add_argument("--follow-camera", action="store_true",
                    help="Use source optical yaw/pitch and registered relative XY in the whole-body preflight")
    ap.add_argument("--source-cameras", type=Path,
                    help="Same-source camera poses for kinematic heading evaluation in Stage 0.0")
    ap.add_argument("--speed", type=float, default=1.,
                    help="Presentation speed relative to the frozen kinematic playback clock")
    ap.add_argument("--input-preview", action="store_true", help="label an archived R1 input without stage acceptance evidence")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--object-mesh", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--scene-points", type=Path, help="scene_points.npz (xyz, rgb)")
    group.add_argument("--scene-asset-dir", type=Path, help="directory with video_scene.glb")
    ap.add_argument("--geometry", type=Path, help="geometry.json with calibrated support boxes")
    ap.add_argument("--support-names", nargs="*", default=None)
    ap.add_argument("--object-label", default="SAM3D object")
    ap.add_argument("--config", type=Path, help="sample input config; fills scene/object arguments")
    ap.add_argument("--max-frames", type=int, default=0, help="diagnostic prefix only; 0 renders all trace rows")
    a = ap.parse_args()
    if a.ik_preflight and (not a.trace or not a.package or a.stage != 0):
        ap.error("--ik-preflight requires --trace and --package at stage 0")
    if a.bimanual_pose_budget and not (a.ik_preflight and a.whole_body and not a.plan_camera_stance):
        ap.error("--bimanual-pose-budget requires a task-facing whole-body IK preflight")
    if a.prepare_first_visible_left and not (a.ik_preflight and a.whole_body):
        ap.error("--prepare-first-visible-left requires full-body IK preflight")
    if a.precomputed_ik and not (a.ik_preflight and a.whole_body
                                 and not (a.plan_camera_stance or a.follow_camera or a.bimanual_pose_budget)):
        ap.error("--precomputed-ik requires whole-body preflight without solver options")
    if a.plan_camera_stance and not (a.source_cameras and a.ik_preflight and a.whole_body):
        ap.error("--plan-camera-stance requires registered cameras and whole-body IK preflight")
    if a.follow_camera and not (a.source_cameras and a.ik_preflight and a.whole_body):
        ap.error("--follow-camera requires --source-cameras, --whole-body and --ik-preflight")
    if a.source_cameras and not a.ik_preflight:
        ap.error("--source-cameras requires --ik-preflight")
    if not 0 < a.speed <= 1:
        ap.error("--speed must be in (0, 1]")
    if a.stage == 1 and not a.package:
        ap.error("Stage 1 requires --package")
    if a.trace is None and not (a.package and (a.stage == 1 or a.input_preview)):
        ap.error("Stage 0 requires --trace, or --package with --input-preview")
    if a.config:
        from stage0_trace import load_config
        config = load_config(str(a.config), ROOT)
        scene_cfg = config.get("scene", {})
        a.scene_points = a.scene_points or scene_cfg.get("scene_points")
        a.scene_asset_dir = a.scene_asset_dir or scene_cfg.get("asset_dir")
        a.geometry = a.geometry or scene_cfg.get("geometry")
        a.support_names = a.support_names or scene_cfg.get("supports", ["table", "chair"])
        a.object_mesh = a.object_mesh or config.get("object_mesh")
        a.object_label = a.object_label if a.object_label != "SAM3D object" \
            else config.get("object_label", a.object_label)
    reference = load_trace(a.trace) if a.trace else None
    if reference is not None and "spatial_geometry_sha256" in reference:
        if not a.package:
            ap.error("A scaled Stage 0 trace requires its spatial_assets package")
        a.geometry = a.package / "geometry.json"
        if sha256(a.geometry) != str(reference["spatial_geometry_sha256"].item()):
            raise ValueError("Stage 0 preview geometry is from another scale")
        a.object_mesh = None
        a.scene_asset_dir = None

    title = f"Stage {a.stage} | R1 kinematic replay"
    if a.ik_preflight:
        if a.plan_camera_stance:
            title = "Stage 0.0 | Camera-side station IK"
        elif a.follow_camera:
            title = "Stage 0.0 | Camera-guided whole-body IK"
        else:
            title = ("Stage 0.0 | Saved whole-body IK" if a.precomputed_ik else
                     "Stage 0.0 | Task-facing whole-body IK" if a.whole_body else
                     "Stage 0.0 | Fixed-route IK preflight")
    registration = None
    texture = None
    if a.package:
        if not a.geometry:
            a.geometry = a.package / "geometry.json"
        geometry = json.loads(Path(a.geometry).read_text())
        pair_path = a.package / "paired_targets.npz"
        manifest_path = a.package / "agile_pair_manifest.json"
        pair_bytes = pair_path.read_bytes()
        pair_sha = hashlib.sha256(pair_bytes).hexdigest()
        if manifest_path.is_file():
            registration = json.loads(manifest_path.read_text())
            if registration["pair_sha256"] != pair_sha:
                raise ValueError("R1 package differs from its contact-window manifest")
            if registration.get("source_video_sha256") and registration["source_video_sha256"] != sha256(a.video):
                raise ValueError("Video differs from the registered source")
            if a.trace and registration.get("stage0_sha256") and registration["stage0_sha256"] != sha256(a.trace):
                raise ValueError("Stage 0 trace differs from the contact-window manifest")
        if a.stage == 1 and not a.input_preview:
            if not registration:
                ap.error("Stage 1 requires a merge manifest, or use --input-preview")
            if not registration["windows"]:
                title = "Stage 1 baseline | zero optimized windows"
        if a.input_preview:
            title = f"Stage {a.stage} review | archived R1 input"
        with np.load(io.BytesIO(pair_bytes), allow_pickle=False) as z:
            pair = {key: z[key] for key in z.files}
        if "spatial_geometry_sha256" in pair and sha256(a.geometry) != str(pair["spatial_geometry_sha256"].item()):
            raise ValueError("Stage 0 preview geometry is from another pair scale")
        object_ids = set(pair["object_ids"].astype(str))
        if len(object_ids) != 1:
            raise ValueError("The R1 renderer requires one tracked object")
        object_id = next(iter(object_ids))
        obj = geometry["objects"][object_id]
        a.object_mesh = a.object_mesh or (Path(a.geometry).parent / obj["mesh"])
        a.object_label = object_id
        if obj.get("texture"):
            texture = Path(a.geometry).parent / obj["texture"]
    elif a.scene_points is None and a.scene_asset_dir is None:
        ap.error('provide --scene-points, --scene-asset-dir, or --package')
    if not a.object_mesh:
        ap.error('provide --object-mesh (or object_mesh in the config)')
    a.object_mesh = Path(a.object_mesh)
    if a.scene_points: a.scene_points = Path(a.scene_points)
    if a.scene_asset_dir: a.scene_asset_dir = Path(a.scene_asset_dir)
    if a.geometry: a.geometry = Path(a.geometry)
    t = reference if a.stage == 0 and reference is not None else package_trace(pair, reference, a.input_preview)
    base_convention = str(reference.get("base_yaw_convention", "world")) if reference is not None else "world"
    if a.ik_preflight:
        if "base_reference_se2" not in pair or not np.array_equal(t["src_frames"], pair["src_frames"]):
            raise ValueError("IK preflight needs a planned base route aligned with the frozen source frames")
        t = {**t, "base_se2": np.asarray(pair["base_reference_se2"], float)}
    if a.package and "base_reference_se2" in pair:
        using_pair_base = a.ik_preflight or a.stage == 1 or reference is None
        same_archived_base = (reference is not None and "base_yaw_convention" not in reference
                              and np.array_equal(reference["src_frames"], pair["src_frames"])
                              and np.array_equal(reference["base_se2"], pair["base_reference_se2"]))
        if using_pair_base or same_archived_base:
            base_convention = str(pair.get("base_yaw_convention", "legacy"))
    if base_convention not in ("world", "r1_relative", "legacy", "incremental"):
        raise ValueError(f"Unknown base yaw convention {base_convention}")
    if base_convention != "world":
        t["base_se2"] = t["base_se2"].copy()
        if base_convention == "r1_relative":
            t["base_se2"][:, :2] += rg.R1_BASE_P[:2]
        yaw0 = Rotation.from_quat(np.asarray(rg.R1_BASE_Q)[[1, 2, 3, 0]]).as_euler("xyz")[2]
        t["base_se2"][:, 2] += yaw0
    n = len(t["src_frames"]) if a.max_frames <= 0 else min(len(t["src_frames"]), a.max_frames)
    xyz, rgb = load_points(a.scene_points) if a.scene_points else (None, None)
    if xyz is not None and reference is not None and "spatial_scale_factor" in reference:
        xyz = np.asarray(xyz, dtype=float) * float(reference["spatial_scale_factor"])

    a.out.mkdir(parents=True, exist_ok=True)
    scene, robot = _build_scene()
    cloud, supports = build_world(scene, a, xyz, rgb)
    actor = add_object(scene, a.object_mesh, texture)
    arm, torso, fingers, left = build_joint_indices(robot)
    selected = arm + torso
    joints = robot.get_active_joints()
    q = robot.get_qpos()
    q[left] = rg.R1_LEFT_START
    q[arm] = rg.R1_RIGHT_PARK
    q[torso] = 0.0
    q[fingers] = 0.045
    robot.set_qpos(q)
    limits = np.vstack((bp._limits("right"), [joints[i].get_limits()[0] for i in torso]))
    limits[6:, 0] = np.maximum(limits[6:, 0], -.25)
    limits[6:, 1] = np.minimum(limits[6:, 1], .25)
    neutral = np.r_[np.asarray(rg.R1_RIGHT_PARK, dtype=float), np.zeros(4)]
    seed = neutral.copy()
    step_limit = np.radians(10.)
    if a.ik_preflight:
        limits = np.vstack([joints[i].get_limits()[0] for i in selected])
        seed = np.asarray(geometry.get("ik_initial_arm_seed_rad", neutral), float)[:len(selected)]
        if seed.shape != neutral.shape or not np.isfinite(seed).all():
            raise ValueError("Invalid initial IK seed in the package")
        seed = np.clip(seed, limits[:, 0], limits[:, 1])
    # Bimanual extension (additive): the optional co-timed left arm of the trace
    # (executor contract T_world_pad_left / left_pad_valid / grip_left).
    left_names = {j.get_name(): i for i, j in enumerate(robot.get_active_joints())}
    left_fingers = [left_names[f"left_gripper_finger_joint{i}"] for i in (1, 2)]
    has_left = "T_world_pad_left" in t
    left_pad = left_valid_mask = grip_left = None
    left_limits = bp._limits("left")
    left_targets = None
    left_preposition_mask = np.zeros(n, dtype=bool)
    if has_left:
        left_pad = np.asarray(t["T_world_pad_left"][:n], float)
        left_valid_mask = np.asarray(t["left_pad_valid"][:n], bool)
        grip_left = np.asarray(t["grip_left"][:n], float) if "grip_left" in t else None
        left_targets = [(left_pad[k, :3, 3], left_pad[k, :3, :3]) if left_valid_mask[k] else None
                        for k in range(n)]
        if a.prepare_first_visible_left:
            visible = np.flatnonzero(left_valid_mask & t["hand_observed_left"][:n])
            if len(visible) and visible[0]:
                first = int(visible[0])
                left_preposition_mask[:first] = ~left_valid_mask[:first]
                for row in np.flatnonzero(left_preposition_mask):
                    left_targets[row] = left_targets[first]
    base_reference = t["base_se2"][:n]
    base_track = base_reference
    solve_route = base_reference
    source_camera_valid = source_head = None
    camera_in_world = False
    if a.source_cameras:
        from stage0_spatial import head_ik_reference, load_source_cameras
        all_frames = t["src_frames"]
        spatial = reference if reference is not None and "spatial_geometry_sha256" in reference else (
            pair if a.package else None)
        full_poses, observed, camera_in_world = load_source_cameras(
            a.source_cameras, all_frames, sha256(a.video), spatial=spatial, geometry=geometry)
        frames, poses, source_camera_valid = all_frames[:n], full_poses[:n], observed[:n]
        root, original_q = robot.get_root_pose(), robot.get_qpos().copy()
        robot.set_root_pose(base_pose(*base_reference[0]))
        q = original_q.copy()
        q[selected] = neutral
        robot.set_qpos(q)
        head_pose = robot.find_link_by_name("zed_link").get_entity_pose().to_transformation_matrix()
        source_head = head_ik_reference(full_poses, observed, all_frames, float(t["video_fps"]),
                                        head_pose, camera_in_world)[:n]
        if a.plan_camera_stance:
            if not camera_in_world:
                raise ValueError("Camera stance planning requires a registered world track")
        robot.set_root_pose(root)
        robot.set_qpos(original_q)
    task_head = body_gap = None
    if a.ik_preflight and a.whole_body:
        support_geometry = {
            name: {**spec, **({"collision_mesh": str(a.geometry.parent / spec["collision_mesh"])}
                             if "collision_mesh" in spec else {})}
            for name, spec in supports.items()
        }
        if a.precomputed_ik:
            from contact_replay_policy import body_support_clearance
            with np.load(a.precomputed_ik, allow_pickle=False) as plan:
                if (str(plan["pair_sha256"].item()) != pair_sha
                        or str(plan["trace_sha256"].item()) != sha256(a.trace)
                        or not np.array_equal(plan["source_frames"], t["src_frames"])
                        or list(plan["joint_names"]) != [joint.get_name() for joint in joints]):
                    raise ValueError("Precomputed IK refers to another pair, trace or robot joint order")
                q_plan = plan["q_fk"]
                base_track = plan["base_world_se2"]
                if (q_plan.shape != (len(t["src_frames"]), len(joints))
                        or base_track.shape != (len(t["src_frames"]), 3)
                        or not (np.isfinite(q_plan).all() and np.isfinite(base_track).all())):
                    raise ValueError("Precomputed IK has invalid joint or base values")
                base_track = base_track[:n]
                arm_track = q_plan[:n, selected + left if has_left else selected]
            if support_geometry:
                body_gap = body_support_clearance(
                    robot, support_geometry, float(geometry.get("support_height_m", .045)))
        elif a.plan_camera_stance:
            from contact_replay_policy import body_support_clearance
            from station_search import solve_contact_stations, station_groups
            reviewed = geometry.get("source_timing_evidence", {}).get("reviewed_source_windows", {})
            groups = station_groups(frames, pair["support_ids"][:n], reviewed)
            body_gap = body_support_clearance(robot, support_geometry, float(geometry.get("support_height_m", .045)))
            task_head = source_head
            base_track, arm_track, stations = solve_contact_stations(
                robot, base_pose, bp._gripper_pad_fk, body_gap, lrt.torso_link_pitch,
                selected + left if has_left else selected,
                np.vstack((limits, left_limits)) if has_left else limits,
                np.r_[seed, rg.R1_LEFT_START] if has_left else seed,
                np.r_[neutral, rg.R1_LEFT_START] if has_left else neutral,
                base_reference, t["T_world_pad"][:n], t["T_world_object"][:n], frames, groups,
                source_head, poses, source_camera_valid, left_targets, left)
            (a.out / "contact_stations.json").write_text(json.dumps(stations, indent=2) + "\n")
        elif has_left:
            dual_selected = selected + left
            dual_limits = np.vstack((limits, left_limits))
            dual_neutral = np.r_[neutral, rg.R1_LEFT_START]
            dual_seed = np.r_[seed, rg.R1_LEFT_START]
            base_track, arm_track, task_head, body_gap = solve_facing_preflight(
                robot, dual_selected, dual_limits, solve_route, t["T_world_pad"][:n], dual_seed,
                dual_neutral, support_geometry, float(geometry.get("support_height_m", .045)),
                left_targets=left_targets, camera_reference=source_head if a.follow_camera else None,
                use_bimanual_pose_budget=a.bimanual_pose_budget)
        else:
            base_track, arm_track, task_head, body_gap = solve_facing_preflight(
                robot, selected, limits, solve_route, t["T_world_pad"][:n], seed, neutral,
                support_geometry, float(geometry.get("support_height_m", .045)), camera_reference=source_head if a.follow_camera else None)
    elif a.whole_body:
        base_track, arm_track = solve_preview_track(
            robot, selected, limits, base_reference, t["T_world_pad"][:n], neutral)
    link = robot.find_link_by_name("right_gripper_link")
    object_xy = t["T_world_object"][:n, :2, 3][t["object_visible"][:n]]
    anchor_pts = [t["base_se2"][:n, :2], object_xy]
    if xyz is not None:
        anchor_pts.insert(0, xyz[:, :2])
    for name in supports:
        anchor_pts.append(np.asarray(supports[name]["center"])[:2][None])
    center = np.median(np.vstack(anchor_pts), axis=0)
    if xyz is not None:
        zlo = float(np.quantile(xyz[:, 2], .02)); zhi = float(np.quantile(xyz[:, 2], .98))
    else:
        zs = np.array([supports[name]["center"][2] for name in supports] or [0.8])
        zlo, zhi = zs.min() - .3, zs.max() + .3
    focus = np.array([center[0], center[1], np.clip((zlo + zhi) / 2, 0.5, 1.5)])
    span = max(float(np.ptp(t["base_se2"][:n, 0])), float(np.ptp(t["base_se2"][:n, 1])),
               float(np.ptp(object_xy, axis=0).max()) if len(object_xy) > 1 else 0.0, 2.0)
    for name in supports:
        span = max(span, 2 * float(np.asarray(supports[name]["half_extents"]).max()))
    dist = max(2.3, span * 1.35)
    front = camera(scene, "world_front", focus, focus + [-dist, -dist, dist * .55], fov=55)
    side = camera(scene, "side", focus, focus + [2.4, -2.8, 1.0], fov=55)
    overhead = camera(scene, "overhead", focus, focus + [.03, -.10, dist * 1.5], fov=55)
    wrist = camera(scene, "wrist", focus, focus + [0., -dist, dist * .3], fov=88)
    for cam, eye in ((front, focus + [-dist, -dist, dist * .55]), (side, focus + [2.4, -2.8, 1.0]),
                     (overhead, focus + [.03, -.10, dist * 1.5]), (wrist, focus + [0., -dist, dist * .3])):
        check_projection(cam, eye, focus)
    camera_to_gripper = rg.look_at_pose([.005, -.095, .085], [rg.PAD_FWD, 0., -.012]).to_transformation_matrix()
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened(): raise RuntimeError(f"cannot open source video: {a.video}")
    source_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if int(t["src_frames"][n - 1]) >= source_count: raise ValueError("trace source frame outside video")
    current = [0]
    fps = float(t["playback_fps"]) * a.speed
    head_link = robot.find_link_by_name("zed_link") if a.ik_preflight else None
    if head_link is not None:
        head_mount = sapien.Pose([0, 0, 0], [.5, .5, -.5, .5])
        head = scene.add_mounted_camera("preflight_head", head_link.entity, head_mount,
                                       480, 270, np.deg2rad(68.99805528259), .001, 30.)
        head.set_fovx(np.deg2rad(100.83704311108994))
        head.set_fovy(np.deg2rad(68.99805528259))
    black_reference = reference if reference is not None else t
    ref_rows = np.searchsorted(black_reference["src_frames"], t["src_frames"][:n])
    black_pad = black_reference["T_world_pad"][ref_rows]
    actual_pad = np.empty((n, 3))
    obj_world = t["T_world_object"][:n, :3, 3]
    hand_status = np.where(t["hand_observed"][:n], "o", "f")
    object_status = np.where(t["object_unavailable"][:n], "u",
                             np.where(t["object_observed"][:n], "o", "f"))
    strips = {"hand": hand_status, "object": object_status}
    pad_status = ["pad"] * n
    obj_status = [{"o": "observed", "f": "filled", "u": "unavailable"}[s] for s in object_status]
    # Left-side render state (bimanual extension).
    left_seed = np.asarray(rg.R1_LEFT_START, float).copy()
    left_status = ["unavailable"] * n if has_left else []
    actual_left_pad = np.full((n, 3), np.nan) if has_left else None
    if has_left:
        observed_left = np.asarray(t["hand_observed_left"][:n], bool)
        filled_left = np.asarray(t["hand_filled_left"][:n], bool)
        strips["hand_left"] = np.where(observed_left, "o", np.where(filled_left, "f", "u"))
        left_status = ["pad" if left_valid_mask[k] else "unavailable" for k in range(n)]
    depth_anchors = set(map(int, t.get("object_depth_anchors", [])))
    prefix = "stage0_0" if a.ik_preflight else f"stage{a.stage}"
    csv_path = a.out / f"{prefix}_frame_errors.csv"
    composite_path = a.out / f"{prefix}_replay.mp4"; wrist_path = a.out / f"{prefix}_wrist.mp4"
    views = (front, side, overhead, wrist)
    head_path = a.out / f"{prefix}_head.mp4"
    head_output = imageio.get_writer(head_path, fps=fps, macro_block_size=2) if a.ik_preflight else nullcontext()
    errors, fallback_frames, preflight_rows = [], [], []
    if a.ik_preflight:
        # The kinematic readback retains rotation axes and both arms for same-frame audits.
        fk_pads = np.full((n, 2, 4, 4), np.nan)
        fk_head = np.empty((n, 4, 4))
        q_fk = np.empty((n, len(joints)))
    errors_left = []
    with csv_path.open("w", newline="") as stream, \
         imageio.get_writer(composite_path, fps=fps, macro_block_size=8) as combined, \
         imageio.get_writer(wrist_path, fps=fps, macro_block_size=8) as wrist_writer, head_output as head_writer:
        writer = csv.writer(stream)
        header = ["source_frame", "pad_position_error_mm", "pad_orientation_error_deg",
                  *[f"right_arm_joint_{i}_rad" for i in range(1, 7)],
                  *[f"torso_joint_{i}_rad" for i in range(1, 5)],
                  "ik_seed_source", "hand_observed", "hand_filled", "object_observed",
                  "object_filled", "object_unavailable", "object_depth_anchor", "contact_blend",
                  "stage0_to_target_mm", "stage0_to_fk_mm",
                  "base_ref_x_m", "base_ref_y_m", "base_ref_yaw_rad",
                  "base_fk_x_m", "base_fk_y_m", "base_fk_yaw_rad", "joint_margin_deg",
                  *(["joint_step_deg", "head_yaw_deg", "head_pitch_deg", "source_camera_observed",
                     "source_yaw_in_reference_deg", "source_pitch_deg", "head_yaw_error_deg",
                     "head_pitch_error_deg", "task_yaw_deg", "head_task_yaw_error_deg",
                     "torso_twist_deg", "torso_max_pitch_deg", "body_proxy_clearance_mm"]
                    if a.ik_preflight else [])]
        if has_left:
            header += ["left_target_to_fk_mm", "left_target_to_fk_deg",
                       "left_hand_observed", "left_hand_filled", "left_hand_missing",
                       "left_grip_command_m"]
        if head_link is not None:
            header.extend(["head_object_center_in_frustum", "head_object_visible_pixels"])
        writer.writerow(header)
        original_source = t.get("original_source_frame")
        for k in range(n):
            src = int(t["src_frames"][k])
            frame_label = (f"Source F{float(original_source[k]):06.1f} | control {src:04d}"
                           if original_source is not None else f"Source F{src:04d}")
            source = frame_rgb(cap, src, current)
            robot.set_root_pose(base_pose(*map(float, base_track[k])))
            target = (t["T_world_pad"][k, :3, 3], t["T_world_pad"][k, :3, :3])
            previous_seed = seed.copy()
            if a.ik_preflight and a.whole_body:
                seed = arm_track[k]
                seed_source = ("precomputed_joint_track" if a.precomputed_ik else
                               "camera_side_station" if a.plan_camera_stance else
                               "source_camera_whole_body" if a.follow_camera else "task_facing_whole_body")
            elif a.ik_preflight:
                lo, hi = limits[:, 0], limits[:, 1]
                if k:
                    lo = np.maximum(lo, previous_seed-step_limit)
                    hi = np.minimum(hi, previous_seed+step_limit)
                seed = bp.limit_aware_resolve(
                    robot, "right", selected, previous_seed, lo, hi, target=target,
                    w_pos=20., w_ori=1., seed=previous_seed,
                    posture_reference=previous_seed if k else None, posture_weight=.35)
                seed_source = "bounded_previous_frame" if k else "package_seed"
            elif a.whole_body:
                seed, seed_source = arm_track[k], "whole_body"
            else:
                seed, _, _, seed_source = solve_arm(robot, selected, target, seed, neutral, limits)
            q = robot.get_qpos()
            if has_left and a.ik_preflight and a.whole_body:
                q[selected] = seed[:len(selected)]
                q[left] = seed[len(selected):]
            else:
                q[selected] = seed
            q[fingers] = t["grip"][k]
            # Left arm: co-solved in the dual whole-body preflight, otherwise a
            # warm-started bounded per-frame IK against its own frozen target.
            if has_left and left_valid_mask[k] and not (a.ik_preflight and a.whole_body):
                lo_l, hi_l = left_limits[:, 0], left_limits[:, 1]
                if k and left_valid_mask[k - 1]:
                    lo_l = np.maximum(lo_l, left_seed-step_limit)
                    hi_l = np.minimum(hi_l, left_seed+step_limit)
                left_seed = bp.limit_aware_resolve(
                    robot, "left", left, left_seed, lo_l, hi_l, target=left_targets[k],
                    w_pos=20., w_ori=1., seed=left_seed,
                    posture_reference=left_seed if (k and left_valid_mask[k - 1]) else None,
                    posture_weight=.35)
                q[left] = left_seed
            elif has_left and a.ik_preflight and a.whole_body:
                left_seed = seed[len(selected):].copy()
            if grip_left is not None and left_valid_mask[k]:
                q[left_fingers] = grip_left[k]
            robot.set_qpos(q)
            actual = bp._gripper_pad_fk(robot, "right", selected, seed)
            pos_mm = float(np.linalg.norm(actual[0] - target[0]) * 1000)
            c = np.clip((np.trace(target[1].T @ actual[1]) - 1) / 2, -1, 1)
            ori_deg = float(np.degrees(np.arccos(c)))
            actual_pad[k] = actual[0]
            left_pos_mm = left_ori_deg = float("nan")
            if has_left and left_valid_mask[k]:
                p_l, R_l = bp._gripper_pad_fk(robot, "left", left, q[left])
                left_pos_mm = float(np.linalg.norm(p_l - left_pad[k, :3, 3]) * 1000)
                cl = np.clip((np.trace(left_pad[k, :3, :3].T @ R_l) - 1) / 2, -1, 1)
                left_ori_deg = float(np.degrees(np.arccos(cl)))
                actual_left_pad[k] = p_l
            errors.append([src, pos_mm, ori_deg])
            if has_left:
                errors_left.append([src, left_pos_mm, left_ori_deg])
            if seed_source == "neutral_fallback":
                fallback_frames.append(src)
            contact_blend = float(t["display_contact_blend"][k]) if "display_contact_blend" in t else None
            extra = []
            if head_link is not None:
                measured_head = head_link.get_entity_pose().to_transformation_matrix()
                fk_head[k] = measured_head
                q_fk[k] = robot.get_qpos()
                fk_pads[k, 0] = np.eye(4)
                fk_pads[k, 0, :3, :3], fk_pads[k, 0, :3, 3] = actual[1], actual[0]
                if has_left and left_valid_mask[k]:
                    fk_pads[k, 1] = np.eye(4)
                    fk_pads[k, 1, :3, :3], fk_pads[k, 1, :3, 3] = R_l, p_l
                v = measured_head[:3, 2]
                yaw, pitch = np.arctan2(v[1], v[0]), np.arctan2(v[2], np.linalg.norm(v[:2]))
                sy, sp = source_head[k, :2] if source_head is not None else (np.nan, np.nan)
                yaw_error = np.arctan2(np.sin(yaw-sy), np.cos(yaw-sy))
                extra = [np.degrees(np.max(np.abs(seed-previous_seed))) if k else 0.,
                         *np.degrees([yaw, pitch]), int(source_camera_valid[k]) if source_camera_valid is not None else 0,
                         *np.degrees([sy, sp, yaw_error, pitch-sp])]
                task_yaw = task_head[k, 0] if task_head is not None else np.nan
                task_yaw_error = np.arctan2(np.sin(yaw-task_yaw), np.cos(yaw-task_yaw))
                extra.extend([*np.degrees([task_yaw, task_yaw_error, seed[9],
                                          np.max(np.abs(lrt.torso_link_pitch(seed[6:9])))]),
                              1000.*body_gap().min() if body_gap is not None else np.nan])
                preflight_rows.append(extra)
            row = [src, pos_mm, ori_deg, *seed[:len(selected)].tolist(), seed_source,
                   bool(t["hand_observed"][k]), bool(t["hand_filled"][k]),
                   bool(t["object_observed"][k]), bool(t["object_filled"][k]),
                   bool(t["object_unavailable"][k]), src in depth_anchors, contact_blend,
                   np.linalg.norm(black_pad[k, :3, 3] - target[0]) * 1000,
                   np.linalg.norm(black_pad[k, :3, 3] - actual[0]) * 1000,
                   *base_reference[k], *base_track[k],
                   np.degrees(np.minimum(seed[:len(selected)]-limits[:, 0],
                                         limits[:, 1]-seed[:len(selected)]).min()), *extra]
            if has_left:
                row += [left_pos_mm, left_ori_deg,
                        bool(t["hand_observed_left"][k]), bool(t["hand_filled_left"][k]),
                        bool(t["hand_missing_left"][k]),
                        float(grip_left[k, 0]) if grip_left is not None and left_valid_mask[k] else ""]
            actor.set_pose(pose(t["T_world_object"][k]))
            visible = bool(t["object_visible"][k])
            side_target = (actual[0] + obj_world[k]) / 2 if visible else actual[0]
            side_eye = side_target + np.array([1.5, -1.5, .7])
            side.entity.set_pose(rg.look_at_pose(side_eye, side_target))
            hide_object(actor, visible)
            hand = link.get_entity_pose().to_transformation_matrix()
            wrist.entity.set_pose(sapien.Pose(hand @ camera_to_gripper))
            scene.update_render()
            images = []
            for cam in views:
                if cam is side and cloud is not None: cloud.disable()
                cam.take_picture()
                im = np.uint8(255 * np.clip(cam.get_picture("Color")[:, :, :3], 0, 1))
                if cam is not wrist:
                    draw_trajectory(im, cam, obj_world[:k + 1], obj_status[:k + 1])
                draw_trajectory(im, cam, black_pad[:k + 1, :3, 3], pad_status[:k + 1], color=(0, 0, 0))
                draw_trajectory(im, cam, actual_pad[:k + 1], pad_status[:k + 1], color=(230, 38, 30))
                if has_left:
                    draw_trajectory(im, cam, left_pad[:k + 1, :3, 3], left_status[:k + 1], color=(70, 110, 255))
                    draw_trajectory(im, cam, actual_left_pad[:k + 1], left_status[:k + 1], color=(225, 70, 200))
                images.append(im)
                if cam is side and cloud is not None: cloud.enable()
            wrist_frame = images[3].copy()
            wrist_writer.append_data(tile_label(wrist_frame, f"Wrist | {frame_label}"))
            src_panel = cv2.resize(source, (640, 360), interpolation=cv2.INTER_AREA)
            src_panel = draw_status_strip(src_panel, strips, k)
            canvas = np.zeros((720, 1600, 3), np.uint8)
            canvas[:, :, :] = 25
            label(canvas, title, (16, 30), .75)
            provenance_label = "archive input; source observations may be unavailable" if a.input_preview \
                else "green/cyan observed, orange gap-filled, red unavailable"
            label(canvas, f"{a.object_label} | {provenance_label}",
                  (16, 60), .5)
            label(canvas, f"{frame_label} | t={src / float(t['video_fps']):.2f}s", (16, 95), .48)
            legend = "Black: input pad R   Red: FK R"
            if has_left:
                legend += "   Blue: input pad L   Magenta: FK L"
            label(canvas, legend + "   |   Kinematic", (16, 120), .48)
            if contact_blend is not None:
                label(canvas, f"Contact correction weight {contact_blend:.2f}", (16, 145), .48)
            canvas[180:540, 0:640] = src_panel
            canvas[0:360, 640:1120] = tile_label(images[0].copy(), "World / front")
            canvas[0:360, 1120:1600] = tile_label(images[1].copy(), "Side / detail")
            canvas[360:720, 640:1120] = tile_label(images[2].copy(), "Overhead")
            if head_link is not None:
                head.take_picture()
                head_image = np.uint8(255 * np.clip(head.get_picture("Color")[:, :, :3], 0, 1))
                local = measured_head[:3, :3].T @ (obj_world[k] - measured_head[:3, 3])
                inside = (local[2] > 0 and abs(local[0]) < local[2]*np.tan(head.fovx/2)
                          and abs(local[1]) < local[2]*np.tan(head.fovy/2))
                pixels = np.count_nonzero(head.get_picture("Segmentation")[:, :, 1] == actor.per_scene_id)
                row.extend([int(inside), int(pixels)])
                canvas[405:675, 1120:1600] = tile_label(head_image.copy(), "R1 head ZED | kinematic")
                head_writer.append_data(tile_label(head_image.copy(), f"R1 head | {frame_label}"))
                if extra[3] and np.isfinite(extra[6]):
                    label(canvas, f"Source yaw error {extra[6]:+.1f} deg | Pitch {extra[7]:+.1f} deg",
                          (16, 148), .46)
                if task_head is not None:
                    label(canvas, f"Task yaw error {extra[9]:+.1f} deg | Torso twist {extra[10]:+.1f} deg",
                          (16, 171), .46)
            else:
                canvas[360:720, 1120:1600] = tile_label(images[3].copy(), "Wrist")
            writer.writerow(row)
            combined.append_data(canvas)
    cap.release()
    e = np.asarray(errors)
    report = {"mode": "archived_input_preview" if a.input_preview else "kinematic_only",
      "stage": a.stage, "frames_rendered": n, "frames_requested": len(t["src_frames"]),
      "package_sha256": pair_sha if a.package else None,
      "source_frame_first_last": [int(t["src_frames"][0]), int(t["src_frames"][n - 1])],
      "playback_fps": fps, "source_frames_are_sampled": bool(np.any(np.diff(t["src_frames"][:n]) != 1)),
      "scene": {"points": str(a.scene_points) if a.scene_points else None,
                "asset_dir": str(a.scene_asset_dir) if a.scene_asset_dir else None,
                "supports": sorted(supports)},
      "ik_solver": "whole-body least squares with backward-seeded initial stance" if a.whole_body else "sequential 6-arm+4-torso fixed-base IK",
      "trace_sha256": sha256(a.trace) if a.trace else None,
      "base_input_convention": base_convention,
      "overlay_colors": {"black": "frozen Stage 0 pad" if reference is not None else "input pad", "red": "kinematic FK"},
      "ik_neutral_fallback_frames": fallback_frames,
      "pad_fk_position_error_mm": {"median": float(np.median(e[:, 1])), "p95": float(np.quantile(e[:, 1], .95)),
                                   "max": float(e[:, 1].max())},
      "pad_fk_orientation_error_deg": {"median": float(np.median(e[:, 2])), "p95": float(np.quantile(e[:, 2], .95)),
                                       "max": float(e[:, 2].max())},
      "hand_observed_rows": int(t["hand_observed"][:n].sum()), "hand_filled_rows": int(t["hand_filled"][:n].sum()),
      "object_observed_rows": int(t["object_observed"][:n].sum()),
      "object_filled_rows": int(t["object_filled"][:n].sum()),
      "object_unavailable_rows": int(t["object_unavailable"][:n].sum()),
      "bimanual": ({
          "left_hand_observed_rows": int(t["hand_observed_left"][:n].sum()),
          "left_hand_filled_rows": int(t["hand_filled_left"][:n].sum()),
          "left_hand_missing_rows": int(t["hand_missing_left"][:n].sum()),
          "left_target_to_fk_mm": {"median": float(np.nanmedian(le[:, 1])),
                                   "p95": float(np.nanquantile(le[:, 1], .95)),
                                   "max": float(np.nanmax(le[:, 1]))},
          "left_target_to_fk_deg": {"median": float(np.nanmedian(le[:, 2])),
                                    "p95": float(np.nanquantile(le[:, 2], .95)),
                                    "max": float(np.nanmax(le[:, 2]))},
          "left_fk_valid_rows": int(np.isfinite(le[:, 1]).sum()),
      } if (le := np.asarray(errors_left, float)).size else None),
      "object_depth_anchor_frames": sorted(depth_anchors),
      "trajectory_overlay": True, "object_label": a.object_label,
      "per_frame_csv": str(csv_path.resolve()),
      "composite": str(composite_path.resolve()), "wrist": str(wrist_path.resolve()),
      "trace": str(a.trace.resolve()) if a.trace else None, "object_mesh": str(a.object_mesh.resolve())}
    if a.ik_preflight:
        rows = np.asarray(preflight_rows, float)
        observed = (rows[:, 3] == 1) & np.isfinite(rows[:, 6:8]).all(axis=1)
        report["head"] = str(head_path.resolve())
        report["stage"] = "0.0"
        readback_path = a.out / "stage0_0_pose_readback.npz"
        ref = source_head if source_head is not None else np.full((n, 5), np.nan)
        np.savez_compressed(
            readback_path, source_frames=t["src_frames"][:n], side_order=["right", "left"],
            T_world_fk_pad=fk_pads, T_world_target_pad_right=t["T_world_pad"][:n],
            T_world_target_pad_left=left_pad if has_left else np.full((n, 4, 4), np.nan),
            left_target_valid=left_valid_mask if has_left else np.zeros(n, bool),
            left_preposition_only=left_preposition_mask,
            right_hand_observed=t["hand_observed"][:n], T_world_head_optical=fk_head,
            source_camera_reference=ref, source_camera_observed=(
                source_camera_valid if source_head is not None else np.zeros(n, bool)),
            base_world_se2=base_track[:n], joint_names=[j.get_name() for j in joints], q_fk=q_fk,
            trace_sha256=sha256(a.trace), pair_sha256=pair_sha, video_sha256=sha256(a.video))
        report["kinematic_pose_readback"] = readback_path.name
        report["ik_solver"] = ("saved whole-body joint and base track" if a.precomputed_ik else
                               "fixed contact stations; previous-frame bounded joint IK" if a.plan_camera_stance else
                               "whole-body IK on the preview route; bounded base yaw and previous-frame joints"
                               if a.whole_body else "fixed planned SE(2); previous-frame warm start and bounded URDF IK")
        if a.precomputed_ik:
            report["precomputed_ik_sha256"] = sha256(a.precomputed_ik)
        report["preflight"] = {
            "ik_heading_target": "precomputed" if a.precomputed_ik else "registered camera" if a.plan_camera_stance else (
                "source camera with task-facing fallback" if a.follow_camera else
                "task-facing" if a.whole_body else "fixed route"),
            "joint_step_limit_deg": float(np.degrees(step_limit)),
            "max_joint_step_deg": float(rows[:, 0].max()),
            "left_preposition_only_rows": int(left_preposition_mask.sum()),
            "bimanual_pose_budget": bool(has_left and a.bimanual_pose_budget),
            "playback_speed": a.speed, "head_reference": (
                "registered world yaw/pitch and relative XY" if camera_in_world else
                "same-source relative yaw and pitch" if source_head is not None else "task-facing fallback"),
            "camera_stance_preview": a.plan_camera_stance,
            "observed_camera_rows": int(observed.sum()),
            "head_yaw_pitch_error_p95_deg": np.quantile(np.abs(rows[observed, 6:8]), .95, axis=0).tolist()
                if observed.any() else None,
            "task_heading_error_p95_deg": float(np.quantile(np.abs(rows[:, 9]), .95)) if task_head is not None else None,
            "torso_twist_abs_p95_deg": float(np.quantile(np.abs(rows[:, 10]), .95)),
            "torso_pitch_abs_p95_deg": float(np.quantile(rows[:, 11], .95)),
            "negative_body_proxy_clearance_rows": int(np.count_nonzero(rows[:, 12] < 0)) if a.whole_body else None,
            "scene_scale": float(t.get("spatial_scale_factor", 1.)),
        }
    (a.out / f"{prefix}_render_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
