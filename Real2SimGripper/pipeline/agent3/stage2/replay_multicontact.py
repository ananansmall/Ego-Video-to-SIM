#!/usr/bin/env python3
"""Generic continuous R1 replay for one tracked object and arbitrary supports.

Package contract:
  paired_targets.npz: src_frames, video_fps, grip_states, grip[N,2],
    T_world_pad[N,4,4], T_world_object[N,4,4], object_ids[N], support_ids[N].
    Optional co-timed left arm: T_world_pad_left[N,4,4], left_pad_valid[N],
    grip_left[N,2]. Object contact/release evidence refers to the primary right hand.
  geometry.json: objects[id]={mesh, mass_kg, ...}; supports[id]=
    {center, half_extents, yaw}; optional object collision_mesh/texture,
    support_height_m, release_support_fraction, base_reference tolerances.
  Grasp aperture, opening commands and stance come from the pair and the sample
  config only; there is no per-video or per-frame selection in this runtime.
  Constant fallbacks that may be overridden per run: release_support_fraction
  (default .5, geometry.json release_support_fraction), the fallback stance
  offset (default .30 m, geometry.json fallback_base_offset_m, used only when
  the pair omits base_reference_se2) and the release stable-frames gate
  (default 3, --stable-support-frames; the >=3 frame threshold of docs/21).
"""
import argparse
import copy
import hashlib
import io
from itertools import count as row_indices
import json
from pathlib import Path
import sys

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "pipeline/shared"), str(ROOT / "pipeline/agent3/stage0"), str(ROOT / "pipeline/agent3/stage2")]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cb_large_range_sim import _build_scene, bp, lrt, rg
from cycle_gate import PairReleaseAdapter, ReleaseGate
from pair_handoff import check_handoff
from release_clearance import carry_support_clearance, tool_support_lift, withdrawal_direction
from contact_replay_policy import (anchored_carry_reference, body_support_clearance, bounded_pad_step,
                                   bounded_release_rejoin, contact_plan, lead_stations,
                                   independent_rest_window, measured_jaw_opening,
                                   aperture_state_edges, protected_transport, right_aperture,
                                   passive_release_bounds, retarget_station, slip_preload_width, source_carry_phase, station_ready)


def asset(package, name):
    path = Path(name)
    return path if path.is_absolute() else package / path


_SEAT_TRI_CACHE = {}


def _support_seat_tris(path):
    """World-positioned collision triangles of a mesh-backed support (cached)."""
    if path not in _SEAT_TRI_CACHE:
        import trimesh
        mesh = trimesh.load(str(path), force="mesh", process=False)
        _SEAT_TRI_CACHE[path] = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    return _SEAT_TRI_CACHE[path]


def _support_seat_surface(vertices, support):
    """(top_z, inside) of a support's collision surface under an object footprint.

    Box supports keep the strict all-vertices footprint test of the auto-grasp
    measured seat. Mesh-backed supports use the same conservative rule as
    carry_support_clearance: highest triangle vertex inside the XY bounding box;
    no overlap means the object is off the support.
    """
    if "collision_mesh" in support:
        tris = _support_seat_tris(support["collision_mesh"])
        lo = vertices[:, :2].min(axis=0)
        hi = vertices[:, :2].max(axis=0)
        under = np.flatnonzero(np.all((tris[:, :, :2].min(axis=1) <= hi)
                                      & (tris[:, :, :2].max(axis=1) >= lo), axis=1))
        if not len(under):
            return 0., False
        return float(tris[under][:, :, 2].max()), True
    center = np.asarray(support["center"], float)
    axes = Rotation.from_euler("z", float(support.get("yaw", 0.))).as_matrix()[:2, :2]
    inside = bool(np.all(np.abs((vertices[:, :2] - center[:2]) @ axes)
                         <= np.asarray(support["half_extents"], float)))
    return float(center[2]), inside


def _probe_support_clearance(probe, frames, support_ids, supports, lift_clearance_mm, approach_rows=None):
    """Compute local wrist lift from the probe dispatch and real robot collision hulls."""
    offsets = np.zeros(len(frames), dtype=float)
    required = ("base_se2_target", "arm_joint_targets", "executed_grip")
    if probe is None or any(key not in probe for key in required):
        return offsets
    base_target = np.asarray(probe["base_se2_target"], float)
    arm_target = np.asarray(probe["arm_joint_targets"], float)
    grip_target = np.asarray(probe["executed_grip"], float)
    base_actual = np.asarray(probe.get("base_se2", base_target), float)
    q_actual = np.asarray(probe.get("q_actual")) if "q_actual" in probe else None
    if (base_target.shape != (len(frames), 3) or base_actual.shape != (len(frames), 3)
            or arm_target.shape[0] != len(frames) or grip_target.shape != (len(frames), 2)
            or (q_actual is not None and q_actual.shape[0] != len(frames))):
        raise ValueError("probe dispatch arrays must align with paired source rows")
    scratch_scene, scratch = _build_scene(planar_base=True)
    joint_map = {joint.get_name(): i for i, joint in enumerate(scratch.get_active_joints())}
    arm_idx = [joint_map[f"right_arm_joint{i}"] for i in range(1, 7)] + [
        joint_map[f"torso_joint{i}"] for i in range(1, 5)]
    finger_idx = [joint_map[f"right_gripper_finger_joint{i}"] for i in (1, 2)]
    if arm_target.shape[1] != len(arm_idx):
        if arm_target.shape[1] < len(arm_idx):
            raise ValueError("probe arm dispatch width does not match the R1 right arm")
        # Dual-arm dispatch: the first len(arm_idx) columns are the solved block
        # (right arm + torso); the opposite hand's columns belong to its own
        # dispatch and are not part of this right-hand clearance probe.
        arm_target = arm_target[:, :len(arm_idx)]
    q = scratch.get_qpos()
    links = {link.get_name(): link for link in scratch.get_links()}
    check_links = ("right_gripper_finger_link1", "right_gripper_finger_link2", "right_realsense_link")
    probe_origin = np.asarray(probe.get("origin_support_ids", np.full(len(frames), ""))).astype(str)
    clearance = np.asarray(probe.get("object_clearance_mm", np.full(len(frames), np.nan)), float)
    carry = np.asarray(probe.get("carry_permitted_rows", np.zeros(len(frames), bool)), bool)
    first_origin = next((str(name) for name in probe_origin if name), "")
    # round1: mesh-backed supports were skipped entirely here (the old guard treated
    # "collision_mesh" as unsupported), so the probe-based approach lift silently
    # returned 0 for every package whose supports carry a collision mesh (456 table,
    # chairbottle desk/chairs) and the wrist camera kept dispatching into the table
    # (456 F47-55). Load their world-positioned collision mesh once and test the same
    # conservative rule carry_support_clearance uses: highest triangle vertex inside
    # the link shape's XY footprint is the local support top.
    mesh_tris = {}
    for name, data in supports.items():
        if "collision_mesh" in data:
            import trimesh
            mesh = trimesh.load(str(data["collision_mesh"]), force="mesh", process=False)
            mesh_tris[name] = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    for i, labelled_support in enumerate(np.asarray(support_ids).astype(str)):
        support_name = probe_origin[i] or labelled_support
        if (approach_rows is not None and not approach_rows[i]) or (approach_rows is None and (support_name != first_origin or carry[i]
                or (np.isfinite(clearance[i]) and clearance[i] >= lift_clearance_mm))):
            continue
        support = supports.get(support_name)
        if (not support or not all(k in support for k in ("center", "half_extents"))
                or ("collision_mesh" not in support and approach_rows is None and "yaw" not in support)):
            continue
        center = np.asarray(support["center"], float)
        half = np.asarray(support["half_extents"], float)
        rot = Rotation.from_euler("z", float(support.get("yaw", 0.))).as_matrix()[:2, :2]
        tris = mesh_tris.get(support_name)
        lift = 0.
        states = [(base_target[i], arm_target[i], grip_target[i])]
        if q_actual is not None:
            states.append((base_actual[i], q_actual[i, arm_idx], q_actual[i, finger_idx]))
        for base_pose, arm_pose, finger_pose in states:
            scratch.set_root_pose(bp.se2_pose(*base_pose))
            q[arm_idx] = arm_pose
            q[finger_idx] = finger_pose
            scratch.set_qpos(q)
            for link_name in check_links:
                link = links.get(link_name)
                if link is None:
                    continue
                link_pose = link.entity.get_pose().to_transformation_matrix()
                for shape in link.get_collision_shapes():
                    local_pose = shape.get_local_pose().to_transformation_matrix()
                    if hasattr(shape, "get_half_size"):
                        h = np.asarray(shape.get_half_size(), float)
                        vertices = np.array([[x, y, z] for x in (-h[0], h[0])
                                             for y in (-h[1], h[1]) for z in (-h[2], h[2])])
                    else:
                        vertices = np.asarray(shape.get_vertices(), float) * np.asarray(shape.get_scale(), float)
                    world = (link_pose @ local_pose @ np.c_[vertices, np.ones(len(vertices))].T).T[:, :3]
                    if tris is not None:
                        # Mesh-backed support: highest collision-mesh vertex inside the
                        # shape's XY footprint is the local support top (same conservative
                        # rule as carry_support_clearance). No gap -> shape is off the
                        # support, no lift needed.
                        lo_xy = world[:, :2].min(axis=0)
                        hi_xy = world[:, :2].max(axis=0)
                        under = np.flatnonzero(np.all(
                            (tris[:, :, :2].min(axis=1) <= hi_xy)
                            & (tris[:, :, :2].max(axis=1) >= lo_xy), axis=1))
                        if len(under):
                            top = float(tris[under][:, :, 2].max())
                            gap = float(np.min(world[:, 2] - top))
                            lift = max(lift, float(shape.get_contact_offset()) + .001 - gap)
                        continue
                    local_xy = (world[:, :2] - center[:2]) @ rot
                    on_top = ((np.abs(local_xy[:, 0]) <= half[0])
                              & (np.abs(local_xy[:, 1]) <= half[1]))
                    if on_top.any():
                        gap = float(np.min(world[on_top, 2] - center[2]))
                        lift = max(lift, float(shape.get_contact_offset()) + .001 - gap)
        offsets[i] = max(0., lift)
    return offsets


def _supported_seat_pose(raw_pose, object_mesh, support_mesh):
    """Align a measured object support face to a mesh-backed local seat plane."""
    triangles = np.asarray(support_mesh.triangles, float)
    normals = np.asarray(support_mesh.face_normals, float)
    xy0 = np.asarray(raw_pose[:2, 3], float)

    def surface_at(xy):
        a, b, c = triangles[:, 0, :2], triangles[:, 1, :2], triangles[:, 2, :2]
        v0, v1, v2 = c - a, b - a, np.asarray(xy, float) - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        valid = (np.abs(den) > 1e-12) & (normals[:, 2] > .8)
        u = np.zeros(len(den)); v = np.zeros(len(den))
        u[valid] = (v2[valid, 0] * v1[valid, 1] - v1[valid, 0] * v2[valid, 1]) / den[valid]
        v[valid] = (v0[valid, 0] * v2[valid, 1] - v2[valid, 0] * v0[valid, 1]) / den[valid]
        inside = valid & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1. + 1e-8)
        rows = np.flatnonzero(inside)
        if not len(rows):
            return None
        z = triangles[rows, 0, 2] + u[rows] * (triangles[rows, 2, 2] - triangles[rows, 0, 2]) \
            + v[rows] * (triangles[rows, 1, 2] - triangles[rows, 0, 2])
        k = rows[int(np.argmax(z))]
        return np.array([xy[0], xy[1], z.max()]), normals[k] / np.linalg.norm(normals[k])

    samples, sample_normals = [], []
    for dx in (-.015, 0., .015):
        for dy in (-.015, 0., .015):
            hit = surface_at(xy0 + [dx, dy])
            if hit is not None:
                samples.append(hit[0]); sample_normals.append(hit[1])
    if len(samples) < 3:
        raise ValueError("destination footprint lacks three mesh-backed seat samples")
    samples = np.asarray(samples)
    design = np.c_[samples[:, :2], np.ones(len(samples))]
    plane = np.linalg.lstsq(design, samples[:, 2], rcond=None)[0]
    residual = samples[:, 2] - design @ plane
    if float(np.sqrt(np.mean(residual**2))) > .003:
        raise ValueError("destination mesh samples do not define a stable local seat plane")
    normal = np.array([-plane[0], -plane[1], 1.]); normal /= np.linalg.norm(normal)
    if np.mean(np.asarray(sample_normals) @ normal) < 0:
        normal = -normal
    support_point = np.r_[xy0, plane[0] * xy0[0] + plane[1] * xy0[1] + plane[2]]
    raw_r = np.asarray(raw_pose[:3, :3], float)
    local_normals = np.asarray(object_mesh.face_normals, float)
    scores = (local_normals @ raw_r.T) @ -normal
    eligible = np.flatnonzero(scores > .8)
    if not len(eligible):
        raise ValueError("object mesh has no support face facing the destination seat")
    rounded, inverse = np.unique(np.round(local_normals[eligible], 3), axis=0, return_inverse=True)
    area = np.asarray(object_mesh.area_faces, float)
    group_area = np.bincount(inverse, weights=area[eligible])
    selected = eligible[inverse == int(np.argmax(group_area))]
    weights = area[selected]
    local_down = np.average(local_normals[selected], axis=0, weights=weights)
    local_down /= np.linalg.norm(local_down)
    local_x = np.array([1., 0., 0.]) - local_down * local_down[0]
    if np.linalg.norm(local_x) < 1e-6:
        local_x = np.array([0., 1., 0.]) - local_down * local_down[1]
    local_x /= np.linalg.norm(local_x)
    local_y = np.cross(local_down, local_x); local_y /= np.linalg.norm(local_y)
    world_down = -normal
    world_x = raw_r @ local_x
    world_x -= world_down * (world_down @ world_x)
    if np.linalg.norm(world_x) < 1e-6:
        raise ValueError("source tangent is parallel to the destination support normal")
    world_x /= np.linalg.norm(world_x)
    world_y = np.cross(world_down, world_x); world_y /= np.linalg.norm(world_y)
    supported_r = np.column_stack((world_x, world_y, world_down)) @ np.column_stack((local_x, local_y, local_down)).T
    vertices = np.asarray(object_mesh.vertices, float)
    bottom_projection = float(np.min((vertices @ supported_r.T) @ normal))
    plane_offset = float(normal @ support_point)
    raw_t = np.asarray(raw_pose[:3, 3], float)
    supported_t = raw_t + normal * (plane_offset - float(normal @ raw_t) - bottom_projection)
    pose = np.eye(4); pose[:3, :3] = supported_r; pose[:3, 3] = supported_t
    angle = float(np.degrees((Rotation.from_matrix(raw_r).inv()
                              * Rotation.from_matrix(supported_r)).magnitude()))
    return pose, angle


def load_shared_config(path):
    """Load the frozen shared Stage 2 policy (add-only over sample geometry)."""
    if path is None:
        return {}
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("shared Stage 2 config must be a JSON object")
    return data


def add_object(scene, package, object_id, data, pose, material):
    mesh = asset(package, data["mesh"])
    collision = asset(package, data.get("collision_mesh", data["mesh"]))
    builder = scene.create_actor_builder()
    builder.set_physx_body_type("dynamic")
    builder.add_convex_collision_from_file(str(collision), material=material)
    builder.add_visual_from_file(str(mesh), material=rg._textured_render_material(str(asset(package, data['texture']))) if data.get('texture') else None)
    body = builder.build(name=str(object_id))
    body.set_pose(sapien.Pose(p=pose[:3, 3],
        q=Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]))
    for component in body.get_components():
        if hasattr(component, "mass"):
            component.mass = float(data["mass_kg"])
    return body


def resolved_supports(package, supports):
    return {name: {**data, **{field: str(asset(package, data[field]))
                             for field in ("collision_mesh", "visual_mesh") if field in data}}
            for name, data in supports.items()}


def add_supports(scene, supports, material, height):
    for name, data in supports.items():
        if "collision_mesh" in data:
            builder = scene.create_actor_builder()
            builder.add_nonconvex_collision_from_file(data["collision_mesh"], material=material)
            if "visual_mesh" in data:
                builder.add_visual_from_file(data["visual_mesh"])
            builder.build_static(name=str(name))
            continue
        center = np.asarray(data["center"], dtype=float)
        yaw = float(data.get("yaw", 0.))
        quat = Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]]
        rg.create_box(scene, sapien.Pose(p=center-[0, 0, height/2], q=quat),
                      [*data["half_extents"], height/2], color=(.55, .58, .6),
                      name=str(name), is_static=True)


def grasp_candidates(package):
    """Use the registered AGILE anchor, mesh depth and calibrated jaw envelope."""
    import trimesh
    manifest = json.loads((package/"agile_pair_manifest.json").read_text())
    handoff = manifest["execution_handoff"]
    with np.load(package/"paired_targets.npz", allow_pickle=False) as pair:
        row = int(np.searchsorted(pair["src_frames"], handoff["grasp_frame"]))
        object_pose = pair["T_world_object"][row]
        anchor = np.linalg.solve(object_pose, pair["T_world_pad"][row])
    if handoff.get("anchor_source") == "opposed_collision_faces":
        if handoff["pair_sha256"] != manifest["pair_sha256"] or handoff["stage0_sha256"] != manifest["stage0_sha256"]:
            raise ValueError("Collision grasp belongs to a different pair or Stage 0 trace")
        anchor = np.asarray(handoff["T_object_pad"], dtype=float)
        if anchor.shape != (4, 4) or not np.isfinite(anchor).all():
            raise ValueError("Invalid registered object-local grasp")
    geometry = json.loads((package/"geometry.json").read_text())
    obj = geometry["objects"][handoff["object_id"]]
    mesh = trimesh.load(str(asset(package, obj.get("collision_mesh", obj["mesh"]))), force="mesh")
    along = np.asarray(mesh.vertices) @ anchor[:3, 0]
    # A short stroke in either direction retains the observed approach axis and
    # brings a different part of the finger pad onto the opposing faces.
    depth_step = min(float(np.ptp(along))/6., rg.PAD_FWD/3.)
    open_width = float(handoff["open_width_m"])
    nominal = float(handoff["closed_width_m"])
    tighter = max(0., nominal - .5*(open_width-nominal))
    for depth, width in ((0., nominal), (0., tighter), (depth_step, tighter),
                         (-depth_step, tighter), (depth_step, nominal), (-depth_step, nominal)):
        pose = anchor.copy()
        pose[:3, 3] += depth*pose[:3, 0]
        yield dict(T_object_pad=pose.tolist(), open_width_m=open_width, closed_width_m=width,
                   approach_offset_mm=1000.*depth)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-base", action="store_true", help="Lock the physical base and solve at the first supplied station")
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stable-support-frames", type=int, default=3)
    parser.add_argument("--support-fraction", type=float)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed relative to the source frame rate")
    parser.add_argument("--contact-policy", action="store_true",
                        help="Probe actual contacts, then replan the same pair with contact-aware transport")
    parser.add_argument("--carry-path", choices=("endpoint", "reference", "source"), default="endpoint",
                        help="Carry from measured pickup to final pose, or follow the frozen object path")
    parser.add_argument("--follow-base-route", action="store_true",
                        help="Solve the arms against the supplied time-aligned SE(2) base trajectory")
    parser.add_argument("--carry-corridor", action="store_true",
                        help="Solve source carry with body clearance and locally retime tracking lag")
    parser.add_argument("--preserve-source-carry-geometry", action="store_true",
                        help="Blend source carry only at the seams and locally slow on measured lag")
    parser.add_argument("--local-source-carry-height", action="store_true",
                        help="Schedule source carry Z lift from swept clearance and terminal hover")
    correction = parser.add_mutually_exclusive_group()
    correction.add_argument("--scene-geometry-correction", action="store_true",
                            help="Use local support clearance and adjust mesh-backed seating")
    correction.add_argument("--mesh-backed-geometry", action="store_true",
                            help="Enable the same correction only when every named task support has a collision mesh")
    parser.add_argument("--evidence-withdrawal-rejoin", action="store_true",
                        help="Rebase the source hand withdrawal on the measured released pose")
    parser.add_argument("--acquire-clearance", action="store_true",
                        help="Settle at authored close events and prove physical lift in the same grasp")
    parser.add_argument("--continuous-seat-ik", action="store_true",
                        help="Keep the measured IK branch during settled, loaded descent")
    parser.add_argument("--carry-slip-feedback", action="store_true",
                        help="Use measured downward object slip to preload a registered right-hand pinch in flight")
    parser.add_argument("--smooth-lift", action="store_true",
                        help="Retime from physical support unloading through lift confirmation")
    parser.add_argument("--rest-before-source-rejoin", action="store_true",
                        help="Clear the released object, verify a second of support, then rejoin with bounded steps")
    parser.add_argument("--continuous-release-rejoin", action="store_true",
                        help="Use previous wrist commands to bound clear retreat and route the return around the released object")
    parser.add_argument("--replay-release-source-tail", action="store_true",
                        help="After the final independent rest, follow the remaining source withdrawal in order")
    parser.add_argument("--keep-torso-on-withdrawal", action="store_true",
                        help="Keep the seated torso command and take bounded arm-only steps after release")
    parser.add_argument("--settled-release", action="store_true",
                        help="Slow seated placement, transfer load gradually, then take a measured clear retreat")
    parser.add_argument("--measured-lock-rejoin", action="store_true",
                        help="Warm-start the right-side tracking branch from measured joints after releasing a base lock")
    parser.add_argument("--pink-acquire-ik", action="store_true",
                        help="Use Pink with a stationary measured base during right-arm acquisition")
    parser.add_argument("--head-camera-track", type=Path,
                        help="Same-source camera extrinsics for a frozen pair")
    parser.add_argument("--no-head-ik", action="store_true",
                        help="Record camera reference and measured head pose with its IK cost disabled")
    parser.add_argument("--record-lower-ik", action="store_true", help="Save the unmodified continuous lowering solution for FK audit")
    parser.add_argument("--preflight-ik-seed", type=Path,
                        help="Use a same-pair Stage 0 bilateral plan as the base route and bounded IK seeds")
    parser.add_argument("--refit-passive-wrist", action="store_true",
                        help="Refit the observed non-holding left wrist after right-arm or torso overrides")
    parser.add_argument("--reserve-passive-release-joints", action="store_true",
                        help="Keep the passive arm on its continuous IK branch inside mechanical stops during release")
    parser.add_argument("--record-issued-drives", action="store_true",
                        help="Record exact per-substep drive commands and initial state for independent replay")
    parser.add_argument("--release-station-view", action="store_true",
                        help="Screen release station yaw for endpoint reach and head visibility before transport")
    parser.add_argument("--release-station-plan", type=Path,
                        help="Verified bilateral and camera station receipt applied during source carry")
    parser.add_argument("--distance-ramped-station", action="store_true",
                        help="Ease the destination correction with translation progress, preserving stationary pivots")
    parser.add_argument("--release-station-xy-offset-m", nargs=2, type=float, metavar=("DX", "DY"),
                        help="Retime a world-frame XY shift into the source-carry release station")
    parser.add_argument("--ik-object-gaze", nargs="?", choices=("whole", "carry", "carry-frustum", "release-frustum"), const="whole",
                        help="Use the mounted camera objective in whole-body planning, optionally only during settled descent")
    parser.add_argument("--auto-grasp", action="store_true",
                        help="Physically screen mesh-aligned grasps before source-path replay")
    parser.add_argument("--progressive-motion", action="store_true",
                        help="Apply progressive base and torso costs after the unchanged contact probe")
    parser.add_argument("--two-pass-smooth", action="store_true", dest="two_pass_smooth",
                        help="Second-pass zero-phase smoothing on free and stable-carry rows only; "
                             "contact/hold rows stay bit-identical")
    parser.add_argument("--no-second-pass", action="store_true", dest="no_second_pass",
                        help="Disable the shared second-pass smoothing (default behavior matches "
                             "shared_stage2_config second_pass.enabled_by_default)")
    parser.add_argument("--config", type=Path, default=None,
                        help="Frozen shared Stage 2 policy JSON (round4/shared_stage2_config.json). "
                             "Only shared thresholds live here; per-sample geometry stays in the pair's geometry.json.")
    parser.add_argument("--coordinate-release-arms", action="store_true",
                        help="Approach the planned release with a 1 s gaze ramp, preserving both wrist targets")
    args = parser.parse_args()
    if args.distance_ramped_station and not args.release_station_plan:
        parser.error("--distance-ramped-station requires --release-station-plan")
    if args.preflight_ik_seed and not args.follow_base_route:
        parser.error("--preflight-ik-seed requires --follow-base-route")
    if args.follow_base_route and (args.carry_path != "source" or args.fixed_base
                                   or args.release_station_view or args.release_station_xy_offset_m is not None):
        parser.error("--follow-base-route requires source carry and a supplied, unmodified base route")
    posture_only = args.release_station_plan and json.loads(args.release_station_plan.read_text()).get("posture_only")
    if args.release_station_plan and ((not args.follow_base_route and not posture_only)
                                      or args.carry_path != "source" or not args.settled_release
                                      or args.ik_object_gaze not in (None, "release-frustum") or args.config is None):
        parser.error("--release-station-plan requires settled source-route replay and a physics config")
    if args.release_station_view and (args.carry_path != "source" or args.fixed_base):
        parser.error("--release-station-view requires a mobile base and --carry-path source")
    if args.release_station_xy_offset_m is not None and (args.carry_path != "source" or args.fixed_base):
        parser.error("--release-station-xy-offset-m requires a mobile base and --carry-path source")
    if args.preserve_source_carry_geometry and (
            args.carry_path != "source" or not (args.scene_geometry_correction or args.mesh_backed_geometry)):
        parser.error("--preserve-source-carry-geometry requires source carry and scene clearance")
    if args.local_source_carry_height and not args.preserve_source_carry_geometry:
        parser.error("--local-source-carry-height requires --preserve-source-carry-geometry")
    if args.carry_corridor and args.carry_path != "source":
        parser.error("--carry-corridor requires --carry-path source")
    if args.rest_before_source_rejoin and not args.settled_release:
        parser.error("--rest-before-source-rejoin requires --settled-release")
    if args.reserve_passive_release_joints and not (args.continuous_release_rejoin and args.refit_passive_wrist):
        parser.error("--reserve-passive-release-joints requires continuous rejoin and passive wrist refit")
    if args.continuous_release_rejoin and not args.rest_before_source_rejoin:
        parser.error("--continuous-release-rejoin requires --rest-before-source-rejoin")
    if args.replay_release_source_tail and not args.continuous_release_rejoin:
        parser.error("--replay-release-source-tail requires --continuous-release-rejoin")
    if args.progressive_motion and not args.contact_policy:
        parser.error("--progressive-motion requires --contact-policy")
    shared = load_shared_config(args.config)
    if (shared.get("verification", {}).get("screen_registered_grasps", False)
            and args.contact_policy and args.settled_release
            and args.carry_path in ("source", "reference")):
        manifest = args.package / "agile_pair_manifest.json"
        if manifest.is_file():
            # The trial reuses the registered source windows, pair and execution seed.
            # Packages without this contract keep their continuous replay path.
            registered = json.loads(manifest.read_text()).get("execution_handoff")
            if registered and registered.get("anchor_source") == "opposed_collision_faces":
                args.acquire_clearance = True
            args.auto_grasp |= args.acquire_clearance and registered is not None
    if args.auto_grasp:
        gates = shared.get("physics_gates", {})
        lift_gate, hold_gate = (float(gates.get(key, 0.))
                                 for key in ("lift_clearance_mm", "lift_hold_mm"))
        if (not args.contact_policy or not args.acquire_clearance or not args.settled_release
                or args.carry_path not in ("source", "reference") or not (args.package/"execution_seed.npz").is_file()
                or args.stable_support_frames < 1 or not np.isfinite([lift_gate, hold_gate]).all()
                or not 0. < hold_gate < lift_gate):
            parser.error("--auto-grasp requires a registered execution pair, contact/acquire/settle "
                         "policy, source or reference carry and positive ordered lift and carry clearances")
    out = args.output.resolve()
    check_handoff(args.package.resolve(), out)
    if args.contact_policy:
        probe_out = out/"contact_probe"
        probe_args = copy.copy(args)
        probe_args.record_issued_drives = False
        probe_args.carry_path = "endpoint"
        probe_args.scene_geometry_correction = False
        probe_args.mesh_backed_geometry = False
        probe_args.evidence_withdrawal_rejoin = False
        probe_args.rest_before_source_rejoin = False
        probe_args.replay_release_source_tail = False
        probe_args.continuous_release_rejoin = False
        probe_args.reserve_passive_release_joints = False
        probe_args.settled_release = False
        probe_args.acquire_clearance = False
        probe_args.carry_corridor = False
        probe_args.preserve_source_carry_geometry = False
        probe_args.local_source_carry_height = False
        probe_args.continuous_seat_ik = False
        probe_args.carry_slip_feedback = False
        probe_args.release_station_view = False
        probe_args.release_station_plan = None
        probe_args.coordinate_release_arms = False
        probe_args.release_station_xy_offset_m = None
        probe_args.ik_object_gaze = False
        probe_args.smooth_lift = False
        probe_args.auto_grasp = False
        probe_args.pink_acquire_ik = False
        replay(probe_args, probe_out, shared)
        with np.load(probe_out/"multicontact_trace.npz", allow_pickle=False) as probe:
            selection = None
            if args.auto_grasp:
                # Select the grasp before comparing transport paths, using the same lift trial.
                trial_args = copy.copy(args)
                trial_args.record_issued_drives = False
                trial_args.carry_path = "source"
                trial_args.release_station_xy_offset_m = None
                trials = []
                for idx, candidate in enumerate(grasp_candidates(args.package.resolve())):
                    trial_out = out/"grasp_trials"/f"{idx:02d}"
                    result = replay(trial_args, trial_out, shared, probe, candidate=candidate, trial=True)
                    trials.append(dict(candidate=candidate, **result))
                    (trial_out/"verdict.json").write_text(json.dumps(trials[-1], indent=2)+"\n")
                    if result["pass"]:
                        selection = candidate
                        break
                (out/"grasp_selection.json").write_text(json.dumps(
                    dict(selected=selection, trials=trials), indent=2)+"\n")
                replay(args, out, shared, probe, candidate=selection)
            else:
                replay(args, out, shared, probe)
    else:
        replay(args, out, shared)


def replay(args, out, shared, probe=None, *, candidate=None, trial=False):
    package = args.package.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pair_bytes = (package/"paired_targets.npz").read_bytes()
    loaded_pair_sha256 = hashlib.sha256(pair_bytes).hexdigest()
    manifest = package/"agile_pair_manifest.json"
    declared_handoff = None
    registered_windows = []
    declared_regrasp_windows = []
    if manifest.is_file():
        _manifest_data = json.loads(manifest.read_text())
        declared_handoff = _manifest_data.get("execution_handoff")
        if _manifest_data["pair_sha256"] != loaded_pair_sha256:
            raise ValueError("R1 pair differs from the contact-window merge output")
        # Shared Stage 2 guard (tasks 2/3): the Stage-1 merged pair carries its
        # *registered* grasp windows (source_frames intervals, corridor-extended) in
        # the manifest.  When the 250 Hz physics probe confirms no hold, the runtime
        # used to see no contact windows at all -> the base was authorized to move
        # through the whole registered grasp opportunity (456 round-3 regression) and
        # second-pass smoothing rewrote the whole trajectory.  These registered
        # intervals are now used as a *plan-time* guard so locomotion and smoothing
        # still protect the grasp/close/descent rows even before physical contact is
        # confirmed; the physics-detach gate below keeps the unconditional authority.
        #
        # Round-2 verdict: a hard pin of the *entire* corridor froze the base through
        # the approach too, so the actual pad could never reach the object when the
        # pair's T_pad_object is pre-attached (object moves with the moving pad target
        # from the window start).  The fallback therefore pins the base only around the
        # *registered contact anchors* (anchor_first..anchor_last from the window's
        # transition zones, or the window interior by default), exactly like the
        # physics-window acquire->anchor->lift sub-lock, instead of the whole corridor.
        for _w in _manifest_data.get("windows", []) or []:
            _sf = _w.get("source_frames")
            _window_name = " ".join(str(_w.get(_key, "")) for _key in
                                    ("window_id", "kind", "role", "label")).lower()
            if (not _w.get("corridor", False) and "grasp" in _window_name
                    and isinstance(_sf, (list, tuple)) and len(_sf) == 2):
                declared_regrasp_windows.append({"first": int(_sf[0]), "last": int(_sf[1]),
                                                  "window_id": _window_name})
            if not (isinstance(_sf, (list, tuple)) and len(_sf) == 2):
                continue
            _entry = int(_sf[0]); _last = int(_sf[1])
            _anchor_first = _entry; _anchor_last = _last
            for _tz in _w.get("transition_zones", []) or []:
                if isinstance(_tz, dict) and _tz.get("role") == "entry" and _tz.get("anchor_first") is not None:
                    _anchor_first = int(_tz["anchor_first"])
                if isinstance(_tz, dict) and _tz.get("role") == "exit" and _tz.get("anchor_last") is not None:
                    _anchor_last = int(_tz["anchor_last"])
            registered_windows.append({
                "first": _entry, "last": _last,
                "anchor_first": _anchor_first, "anchor_last": _anchor_last})
        registered_windows.sort(key=lambda w: w["first"])
    if probe is not None and str(probe["loaded_pair_sha256"]) != loaded_pair_sha256:
        raise ValueError("Pair changed between contact probe and continuous replay")
    targets = np.load(io.BytesIO(pair_bytes), allow_pickle=False)
    geometry = (package/"geometry.json").read_bytes()
    if "spatial_geometry_sha256" in targets:
        if hashlib.sha256(geometry).hexdigest() != str(targets["spatial_geometry_sha256"].item()):
            raise ValueError("Physics scene differs from the frozen Stage 0 scale")
    meta = json.loads(geometry)
    if args.release_station_xy_offset_m is not None:
        xy_offset = np.asarray(args.release_station_xy_offset_m, float)
        xy_limit = float(meta.get("base_reference_xy_tolerance_m", .35))
        if (xy_offset.shape != (2,) or not np.isfinite(xy_offset).all()
                or not np.isfinite(xy_limit) or xy_limit <= 0.
                or np.linalg.norm(xy_offset) > xy_limit + 1e-9):
            raise ValueError("release station XY offset must be finite and within the pair base-reference radius")
    station_plan_path = getattr(args, "release_station_plan", None)
    station_plan = None
    station_pickup_grasp = None
    if station_plan_path is not None:
        raw_plan = station_plan_path.read_bytes()
        station_plan = json.loads(raw_plan)
        inputs = {
            "pair_sha256": loaded_pair_sha256,
            "geometry_sha256": hashlib.sha256(geometry).hexdigest(),
            "physics_config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "urdf_sha256": hashlib.sha256(Path(bp.R1_URDF).read_bytes()).hexdigest(),
        }
        if any(station_plan.get(name) != value for name, value in inputs.items()):
            raise ValueError("Release station receipt does not bind this pair, geometry, config and robot")
        selected = station_plan.get("selected")
        if not selected or selected.get("status") != "eligible":
            raise ValueError("Release station receipt has no eligible station")
        station_delta = np.asarray(selected["offset_world_m_rad"], float)
        nominal = np.asarray(station_plan["nominal_station_world_m_rad"], float)
        station_torso = np.asarray(selected["torso_reference_rad"], float)
        carry_station_torso = np.asarray(station_plan.get("carry_torso_reference_rad", station_torso), float)
        if (station_delta.shape != (3,) or nominal.shape != (3,) or station_torso.shape != (4,) or carry_station_torso.shape != (4,)
                or not np.isfinite(np.r_[station_delta, nominal, station_torso, carry_station_torso]).all()):
            raise ValueError("Release station pose or torso reference is invalid")
        station_goal_world = nominal + station_delta
        pickup = station_plan.get("pickup_grasp")
        if pickup is not None:
            station_pickup_grasp = np.asarray(pickup["object_to_pad"], float)
            if (station_pickup_grasp.shape != (4, 4) or not np.isfinite(station_pickup_grasp).all()
                    or not np.allclose(station_pickup_grasp[3], [0, 0, 0, 1])
                    or not np.allclose(station_pickup_grasp[:3, :3].T @ station_pickup_grasp[:3, :3],
                                       np.eye(3), atol=1e-6)
                    or np.linalg.det(station_pickup_grasp[:3, :3]) <= 0):
                raise ValueError("Release station pickup grasp must be a finite rigid pose")
        station_plan_sha = hashlib.sha256(raw_plan).hexdigest()
    verify_signed_release_support = bool(
        station_plan is not None and station_plan.get("verify_signed_release_support") is True)
    rebase_all_arrivals = bool(
        station_plan is not None and station_plan.get("rebase_all_arrivals") is True)
    defer_regrasp = bool(station_plan and station_plan.get("defer_registered_regrasp"))
    terminal_load_feedback = bool(station_plan and station_plan.get("terminal_load_feedback"))
    terminal_transfer = bool(terminal_load_feedback and station_plan.get("terminal_transfer_on_load"))
    protect_before_regrasp = bool(station_plan and station_plan.get("camera_after_verified_regrasp"))
    if defer_regrasp and not (args.rest_before_source_rejoin and args.acquire_clearance
                             and verify_signed_release_support):
        raise ValueError("Deferred regrasp requires clearance, independent rest and signed release support")
    supports, objects = resolved_supports(package, meta["supports"]), meta["objects"]
    required = ("src_frames", "video_fps", "grip_states", "grip",
                "T_world_pad", "T_world_object", "object_ids", "support_ids")
    missing = [k for k in required if k not in targets]
    if missing:
        raise ValueError("pair missing fields: " + ", ".join(missing))
    frames = np.asarray(targets["src_frames"], dtype=int)
    states = np.asarray(targets["grip_states"])
    grip = np.asarray(targets["grip"], dtype=float)
    pad = np.asarray(targets["T_world_pad"], dtype=float)
    reference = np.asarray(targets["T_world_object"], dtype=float)
    object_ids = np.asarray(targets["object_ids"]).astype(str)
    support_ids = np.asarray(targets["support_ids"]).astype(str)
    for event in meta.get("multi_release_events", []):
        window = event.get("source_window")
        if ("regrasp" not in event.get("event_id", "").lower()
                or not isinstance(window, list) or len(window) != 2
                or not all(isinstance(f, int) for f in window)):
            continue
        rows = (window[0] <= frames) & (frames <= window[1])
        if (rows.any()
                and np.all(support_ids[rows] == event.get("support_actor_id"))
                and np.all(object_ids[rows] == event.get("object_actor_id"))):
            declared_regrasp_windows.append(dict(first=window[0], last=window[1],
                                                 window_id=event["event_id"], same_support=True))
    n = len(frames)
    if n < 2 or not np.array_equal(np.diff(frames), np.ones(n-1, dtype=int)):
        raise ValueError("paired trajectory must contain contiguous video frames")
    if any(len(x) != n for x in (states, grip, pad, reference, object_ids, support_ids)):
        raise ValueError("pair arrays must have equal frame counts")
    if grip.shape != (n, 2) or pad.shape != (n, 4, 4) or reference.shape != (n, 4, 4):
        raise ValueError("expected grip[N,2] and pose arrays[N,4,4]")
    if not np.isfinite(grip).all() or not np.isfinite(pad).all() or not np.isfinite(reference).all():
        raise ValueError("pair contains non-finite targets")
    pad_left = np.asarray(targets["T_world_pad_left"], float) if "T_world_pad_left" in targets else None
    if pad_left is None and ("left_pad_valid" in targets or "grip_left" in targets):
        raise ValueError("left_pad_valid and grip_left require T_world_pad_left")
    left_valid = np.zeros(n, dtype=bool)
    grip_left = None
    if pad_left is not None:
        if pad_left.shape != pad.shape:
            raise ValueError("T_world_pad_left must align with the right pad targets")
        finite = np.isfinite(pad_left).all(axis=(1, 2))
        left_valid = np.asarray(targets["left_pad_valid"], dtype=bool) if "left_pad_valid" in targets else finite.copy()
        if left_valid.shape != (n,) or np.any(left_valid & ~finite):
            raise ValueError("left_pad_valid must label finite left poses on the same timeline")
        if "grip_left" in targets:
            grip_left = np.asarray(targets["grip_left"], float)
            if grip_left.shape != grip.shape or not np.isfinite(grip_left[left_valid]).all():
                raise ValueError("grip_left must have two finite joint targets on each valid left row")
    execution_seed = None
    parked_left = None
    if declared_handoff is not None:
        seed_bytes = (package/"execution_seed.npz").read_bytes()
        if hashlib.sha256(seed_bytes).hexdigest() != declared_handoff["seed_sha256"]:
            raise ValueError("Physical execution seed digest mismatch")
        with np.load(io.BytesIO(seed_bytes), allow_pickle=False) as seed:
            if not np.array_equal(seed["source_frames"], frames):
                raise ValueError("Physical execution seed is on another source timeline")
            seed_base = seed["base_world_se2"]
            seed_arm = seed["arm_joints_rad"]
            if "parked_left_rad" in seed:
                parked_left = seed["parked_left_rad"]
        if (seed_base.shape != (n, 3) or seed_arm.shape != (n, 10)
                or not np.isfinite(seed_base).all() or not np.isfinite(seed_arm).all()):
            raise ValueError("Physical execution seed has invalid base or joint data")
        close_idx = int(np.searchsorted(frames, declared_handoff["grasp_frame"]))
        release_idx = int(np.searchsorted(frames, declared_handoff["release_frame"]))
        closed_width = float(declared_handoff["closed_width_m"])
        open_width = float(declared_handoff["open_width_m"])
        if not (0 <= close_idx < release_idx < n
                and frames[close_idx] == declared_handoff["grasp_frame"]
                and frames[release_idx] == declared_handoff["release_frame"]
                and object_ids[close_idx] == object_ids[release_idx] == declared_handoff["object_id"]
                and support_ids[release_idx] == declared_handoff["target_support"]
                and support_ids[release_idx] in supports
                and 0 <= closed_width < open_width <= lrt.GRIP_MAX):
            raise ValueError("Invalid grasp or release event in execution handoff")
        execution_seed = (seed_base, seed_arm)
    source_pad = pad.copy()
    source_pad_left = pad_left
    mesh_handoff = declared_handoff is not None and declared_handoff.get("anchor_source") == "opposed_collision_faces"
    if candidate is not None or mesh_handoff:
        grasp_spec = candidate if candidate is not None else declared_handoff
        open_width, closed_width = grasp_spec["open_width_m"], grasp_spec["closed_width_m"]
        candidate_anchor = np.asarray(grasp_spec["T_object_pad"], dtype=float)
        # Warm-up, screening and execution must approach the object with the
        # same R1 tool frame. The raw AGILE wrist can use the opposite roll.
        row_weights = targets["contact_blend"]
        for row in np.flatnonzero(row_weights > 0):
            proposal = reference[row] @ candidate_anchor
            current = pad[row]
            if mesh_handoff:
                current[:] = targets["T_world_pad_retarget"][row]
            rotation = Rotation.from_matrix(current[:3, :3].T @ proposal[:3, :3]).as_rotvec()
            t = row_weights[row]
            current[:3, :3] = current[:3, :3] @ Rotation.from_rotvec(t*rotation).as_matrix()
            current[:3, 3] += t*(proposal[:3, 3]-current[:3, 3])
            if mesh_handoff:
                grip[row] = (1 - t)*targets["grip_retarget"][row] + t*closed_width
        pad[close_idx] = reference[close_idx] @ candidate_anchor
        if mesh_handoff:
            grip[close_idx] = closed_width
    plans = []
    priority = np.ones((n, 2))
    if probe is not None:
        observed = np.ones(n, bool)
        support_steps = probe["support_impulse_by_name"].sum(axis=0)
        if "ground_contact_substeps" in probe:
            support_steps = support_steps + (probe["ground_contact_substeps"] > 0)
        right_plan = contact_plan(frames, pad, reference, grip.max(1), observed,
                                  probe["actual_pad"], probe["actual_object"],
                                  probe["bilateral_substeps"], support_steps, probe["physics_substeps"])
        if "placement_refinement" in meta:
            with np.load(asset(package, meta["placement_refinement"]), allow_pickle=False) as refine:
                refined = np.asarray(refine["T_world_pad"], dtype=float)
                mask = np.asarray(refine["valid"], dtype=bool)
                if (not np.array_equal(refine["src_frames"], frames) or refined.shape != pad.shape
                        or mask.shape != (n,) or np.any(mask & ~right_plan.holder)
                        or not np.isfinite(refined[mask]).all()):
                    raise ValueError("placement refinement must align with the probed held rows")
                right_plan.pad[mask] = refined[mask]
                right_plan.command_anchor[mask] = np.linalg.solve(reference[mask], refined[mask])
        plans.append(right_plan)
        pad = right_plan.pad
        if grip_left is not None and "actual_pad_left" in probe:
            left_plan = contact_plan(frames, pad_left, reference, grip_left.max(1), left_valid,
                                     probe["actual_pad_left"], probe["actual_object"],
                                     probe["bilateral_substeps_left"], support_steps, probe["physics_substeps"])
            plans.append(left_plan)
            pad_left = left_plan.pad
            priority[left_plan.holder & ~right_plan.holder, 0] = .25
            priority[right_plan.holder & ~left_plan.holder & left_valid, 1] = .25
        else:
            priority[right_plan.holder & left_valid, 1] = .25

    object_names = set(object_ids)
    if len(object_names) != 1:
        raise ValueError("this runtime supports one tracked object across multiple supports")
    object_id = next(iter(object_names))
    if object_id not in objects:
        raise ValueError(f"no geometry.objects entry for {object_id}")
    active_supports = set(support_ids) - {""}
    if not active_supports or not active_supports <= set(supports):
        raise ValueError("support_ids must name geometry.supports entries")
    fps = float(np.asarray(targets["video_fps"]).reshape(-1)[0])
    if not np.isfinite(fps) or fps <= 0 or fps > 250:
        raise ValueError("video_fps must be in (0,250]")
    if not np.isfinite(args.speed) or not 0 < args.speed <= 1:
        raise ValueError("speed must be in (0,1]")
    playback_fps = fps * args.speed
    mass = float(objects[object_id]["mass_kg"])
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("object mass_kg must be positive")
    support_fraction = args.support_fraction
    if support_fraction is None:
        support_fraction = float(meta.get("release_support_fraction", .5))
    if not 0 < support_fraction <= 1 or args.stable_support_frames < 1:
        raise ValueError("support fraction and stable frame count must be positive")
    use_scene_geometry = args.scene_geometry_correction or (
        args.mesh_backed_geometry and bool(active_supports)
        and all(supports[name].get("collision_mesh") for name in active_supports))

    scene, robot = _build_scene(planar_base=True)
    if not np.isclose(scene.get_timestep(), 1/250):
        raise ValueError("R1 scene must run at 250 Hz")
    object_dynamic_friction = .9
    finger_stiffness = 4000.
    material = scene.create_physical_material(1., object_dynamic_friction, 0.)
    add_supports(scene, supports, material, float(meta.get("support_height_m", .045)))
    body = add_object(scene, package, object_id, objects[object_id], reference[0], material)

    joints = robot.get_active_joints()
    ji = {joint.get_name(): i for i, joint in enumerate(joints)}
    planar = [ji[name] for name in ("planar_joint_x", "planar_joint_y", "planar_joint_yaw")]
    arm = [ji[f"right_arm_joint{i}"] for i in range(1, 7)]
    torso = [ji[f"torso_joint{i}"] for i in range(1, 5)]
    arm += torso
    fingers = [ji[f"right_gripper_finger_joint{i}"] for i in (1, 2)]
    slow_close, slow_open = aperture_state_edges(states, grip.max(axis=1))
    if execution_seed is not None:
        slow_close, slow_open = [close_idx], [release_idx]
    if args.acquire_clearance and slow_close:
        approach_rows = np.arange(n) < slow_close[0]
        origin_support = next((name for name in support_ids if name in supports), "")
        initial_supports = np.where(np.isin(support_ids, list(supports)), support_ids, origin_support)
        approach_clearance_m = _probe_support_clearance(
            probe, frames, initial_supports, supports, np.inf, approach_rows)
    elif probe is not None and slow_close:
        # round1: lift the authored approach whenever the probe actually recorded the
        # gripper/realsense hulls under a support top before the close event (456 F47
        # wrist-camera table contact). Data-driven: rows the probe kept clear get a
        # zero offset and stay bit-identical. Gate values are untouched.
        approach_rows = np.arange(n) < slow_close[0]
        origin_support = next((name for name in support_ids if name in supports), "")
        initial_supports = np.where(np.isin(support_ids, list(supports)), support_ids, origin_support)
        approach_clearance_m = _probe_support_clearance(
            probe, frames, initial_supports, supports, np.inf, approach_rows)
    else:
        approach_clearance_m = (_probe_support_clearance(
        probe, frames, support_ids, supports,
        float(shared.get("physics_gates", {}).get("lift_clearance_mm", 0.)))
        if use_scene_geometry else np.zeros(n, dtype=float))
    if np.any(approach_clearance_m > 0.):
        pad[:, 2, 3] += approach_clearance_m
        if plans:
            plans[0].pad[:] = pad
            plans[0].command_anchor[:] = np.linalg.solve(reference, pad)
    left = [ji[f"left_arm_joint{i}"] for i in range(1, 7)]
    q = robot.get_qpos()
    q[left] = rg.R1_LEFT_START
    # Shared Stage 2 (task 1): 无左手任务的样本把左臂停在 R1_LEFT_START (闲置), 但夹爪
    # 指关节默认 q=0 完全闭合, 两个手指 link 每帧自碰 —— 污染所有样本的
    # robot_self_collision_frames (实测 300/300)。闲置手停在张开位 (指关节置为上限
    # GRIP_MAX≈0.05), 让接触判定只反映真实的自碰/任务接触 (有左手任务时下方
    # left_gripper_finger_joint 会被真实驱动, 本行仅当没有任何有效左手行时生效)。
    left_fp = [ji[f"left_gripper_finger_joint{i}"] for i in (1, 2)]
    if not left_valid.any():
        # 无左手任务: 把闲置左臂夹爪停在张开位。仅 set_qpos 不够 —— SAPIEN 指关节的
        # drive_target 默认 = 关节初始值 (0=闭合), 步进时 PD 会把它拉回闭合重新自碰。
        # 必须同时把 drive_target 设为张开位, 让闲置手在整个回放期保持张开。
        for _j in left_fp:
            _open = float(joints[_j].get_limits()[0][1])
            q[_j] = _open
            joints[_j].set_drive_target(_open)
        if parked_left is not None:
            left_limits = bp._limits("left")
            if (parked_left.shape != (len(left),) or not np.isfinite(parked_left).all()
                    or np.any(parked_left < left_limits[:, 0]) or np.any(parked_left > left_limits[:, 1])):
                raise ValueError("invalid parked left arm in execution seed")
            q[left] = parked_left
    robot.set_qpos(q)
    limits = np.vstack((bp._limits("right"), [joints[i].get_limits()[0] for i in torso]))
    if station_plan is not None:
        torso_refs = np.stack((station_torso, carry_station_torso))
        if np.any(torso_refs < limits[6:10, 0]) or np.any(torso_refs > limits[6:10, 1]):
            raise ValueError("Screened torso reference exceeds mechanical limits")
    secondary = None
    left_fingers = [ji[f"left_gripper_finger_joint{i}"] for i in (1, 2)]
    if np.any(left_valid):
        arm += left
        limits = np.vstack((limits, bp._limits("left")))
        secondary = [(P[:3, 3], P[:3, :3]) if valid else None for P, valid in zip(pad_left, left_valid)]
    pitch_limit = np.asarray(meta.get("torso_pitch_limit_deg",
                                      shared.get("torso", {}).get("pitch_limit_deg", [12., 16., 18.])),
                             dtype=float)
    tracking_margin = np.asarray(meta.get("torso_pitch_tracking_margin_deg",
                                          shared.get("torso", {}).get("tracking_margin_deg", [3., 5., 5.])),
                                 dtype=float)
    if (pitch_limit.shape != (3,) or tracking_margin.shape != (3,) or not np.isfinite(pitch_limit).all()
            or not np.isfinite(tracking_margin).all() or np.any(tracking_margin < 0.)
            or np.any(pitch_limit <= tracking_margin) or np.any(pitch_limit > 90.)):
        raise ValueError("invalid torso pitch limits or tracking margin")
    w_base = float(meta.get("base_reference_weight", 3.))
    if not np.isfinite(w_base) or w_base < 0.:
        raise ValueError("base_reference_weight must be finite and nonnegative")
    w_ori = float(meta.get("ik_orientation_weight", 4.))
    if not np.isfinite(w_ori) or w_ori <= 0.:
        raise ValueError("ik_orientation_weight must be finite and positive")
    drive_stiffness = np.full(len(joints), np.nan)
    drive_damping = np.full(len(joints), np.nan)
    drive_force_limit = np.full(len(joints), np.nan)
    for i, joint in enumerate(joints):
        if i in fingers or (grip_left is not None and secondary is not None and i in left_fingers):
            joint.set_drive_property(stiffness=finger_stiffness, damping=120., force_limit=28.)
            drive_stiffness[i], drive_damping[i], drive_force_limit[i] = finger_stiffness, 120., 28.
        elif i in planar:
            joint.set_drive_property(stiffness=35000., damping=3000., force_limit=5000.)
            drive_stiffness[i], drive_damping[i], drive_force_limit[i] = 35000., 3000., 5000.
        else:
            joint.set_drive_property(stiffness=2400., damping=150.)
            drive_stiffness[i], drive_damping[i] = 2400., 150.

    base_ref = np.asarray(targets["base_reference_se2"], dtype=float) if "base_reference_se2" in targets else None
    if base_ref is None and args.follow_base_route:
        raise ValueError("following an authored base route requires base_reference_se2")
    if base_ref is None:
        # Fallback stance when the pair carries no base_reference_se2: stand behind the
        # pad line by the deepest support half-extent plus a fixed offset. The offset is
        # per-run geometry (geometry.json fallback_base_offset_m); samples must provide
        # base_reference_se2 in the pair for a calibrated stance.
        fallback_offset = float(meta.get("fallback_base_offset_m", .30))
        base_ref = np.zeros((n, 3))
        base_ref[:, :2] = pad[:, :2, 3]
        base_ref[:, 0] -= max(float(d["half_extents"][0]) for d in supports.values()) + fallback_offset
    else:
        base_ref = base_ref.copy()
    if base_ref.shape != (n, 3) or not np.isfinite(base_ref).all():
        raise ValueError("base_reference_se2 must have shape [N,3]")
    initial_xy = np.asarray(rg.R1_BASE_P)[:2]
    initial_yaw = Rotation.from_quat(np.asarray(rg.R1_BASE_Q)[[1, 2, 3, 0]]).as_euler("xyz")[2]
    yaw_convention = str(targets["base_yaw_convention"]) if "base_yaw_convention" in targets else "legacy"
    if yaw_convention not in ("world", "r1_relative", "legacy", "incremental"):
        raise ValueError("Unknown base yaw convention %r" % yaw_convention)
    # round14 base-convention fix: base_reference_se2 frame semantics.
    #   world       = absolute world SE2 (xy + abs yaw); solver ref is relative -> subtract initial.
    #   incremental = old default: xy already relative to initial, yaw absolute (legacy authored).
    #   r1_relative = full-relative authored since stance rewrite (xy AND yaw relative to
    #                 initial) -> do NOT subtract again; pair is already in solver ref frame.
    #   legacy      = no convention key -> identical to old default behaviour (incremental),
    #                 preserving prior runs byte-for-byte.
    if yaw_convention in ("world",):
        base_ref[:, 2] -= initial_yaw
        base_ref[:, :2] -= initial_xy
    elif yaw_convention in ("legacy", "incremental"):
        base_ref[:, :2] -= initial_xy
    # r1_relative: no-op (already relative)
    preflight_ik_sha256 = trajectory_seed = None
    if getattr(args, "preflight_ik_seed", None):
        plan_bytes = args.preflight_ik_seed.read_bytes()
        with np.load(io.BytesIO(plan_bytes), allow_pickle=False) as plan:
            active_names = [joint.get_name() for joint in joints if joint.get_name() not in
                            ("planar_joint_x", "planar_joint_y", "planar_joint_yaw")]
            if (secondary is None or not manifest.is_file()
                    or str(plan["pair_sha256"].item()) != loaded_pair_sha256
                    or str(plan["trace_sha256"].item()) != _manifest_data.get("stage0_sha256")
                    or not np.array_equal(plan["source_frames"], frames)
                    or set(plan["joint_names"]) != set(active_names)
                    or len(plan["joint_names"]) != len(active_names)):
                raise ValueError("Preflight IK is not for this bilateral pair, timeline and R1 model")
            mapping = {name: idx for idx, name in enumerate(plan["joint_names"])}
            plan_q = plan["q_fk"]
            plan_base = plan["base_world_se2"]
            if (plan_q.shape != (n, len(active_names)) or plan_base.shape != (n, 3)
                    or not (np.isfinite(plan_q).all() and np.isfinite(plan_base).all())):
                raise ValueError("Preflight IK contains invalid base or joint values")
            plan_arm = plan_q[:, [mapping[joints[idx].get_name()] for idx in arm]]
        base_ref = plan_base - np.r_[initial_xy, initial_yaw]
        trajectory_seed = np.c_[np.zeros((n, 3)), plan_arm]
        preflight_ik_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    base_ref[:, 2] = np.unwrap(base_ref[:, 2])
    station_phase = np.arange(n, dtype=float)
    if args.fixed_base and "base_reference_se2" not in targets:
        raise ValueError("--fixed-base requires a supplied initial station")
    fixed_station = base_ref[0].copy() if args.fixed_base else None
    original_base_ref = base_ref
    if plans and not args.follow_base_route:
        width = grip.max(1)
        edges = np.flatnonzero(states[1:] != states[:-1])+1
        lookahead = max(1, round(.14*fps))
        cues = [frames[k] for k in edges
                if np.max(np.abs(width[k:min(n,k+lookahead)]-width[k-1])) > .002]
        base_ref, station_phase = lead_stations(base_ref, frames, plans, fps, cues)
    target_p, target_R = pad[:, :3, 3], pad[:, :3, :3]
    # round5 计划侧 acquire 冻结 (共享执行时序的计划侧一半): 抓取尝试段内把底盘
    # 参考钉在到站站位再解全身 IK —— 否则 q_plan 按"会移动的计划底盘"解出, 执行
    # 钉住底盘后腕部世界目标失控 (r6 456 计划 FK 对下发 776mm P50 的计划侧根因)。
    # 跨度: 物理窗口用 acquired-lock .. lifted; 无物理确认时用已注册锚
    # anchor_first-lock .. anchor_first+acquire_freeze_span_s_after_anchor。
    # 执行侧 acquire_lock 用同一跨度; 抬升确认后按计划搬运, 释放后重新武装。
    target_p, target_R = pad[:, :3, 3], pad[:, :3, :3]
    _tr_early = shared.get("transport", {}) if isinstance(shared, dict) else {}
    _sk = shared.get("ik", {}) if isinstance(shared, dict) else {}
    # Posture preferences enter the IK residual only; the URDF and
    # adjacent-command speed bounds still apply independently.
    planning_pitch = np.radians(pitch_limit - tracking_margin)
    torso_tilt_weight = float(_sk.get("torso_soft_tilt_weight", 2.))
    torso_swing_weight = float(_sk.get("torso_swing_weight", 1.))
    posture_cost = dict(soft_pitch_env=planning_pitch, soft_pitch_weight=torso_tilt_weight)
    stage0_start_clearance = None
    use_stage0_start = False
    if execution_seed is not None:
        startup_q = q.copy()
        startup_q[planar] = (seed_base[0] if trajectory_seed is None else plan_base[0])
        startup_sel = arm[:10] if trajectory_seed is None else arm
        startup_source = seed_arm[0] if trajectory_seed is None else plan_arm[0]
        bounds = limits[:len(startup_sel)]
        seed_joints = np.clip(startup_source, bounds[:, 0], bounds[:, 1])
        startup_q[startup_sel], startup_q[fingers] = seed_joints, open_width
        original_root = robot.get_root_pose()
        robot.set_root_pose(sapien.Pose())
        robot.set_qpos(startup_q)
        stage0_start_clearance = float(body_support_clearance(
            robot, supports, float(meta.get("support_height_m", .045)))().min())
        robot.set_root_pose(original_root)
        robot.set_qpos(q)
        use_stage0_start = stage0_start_clearance >= 0.
        if use_stage0_start:
            # Only the standing start is carried over. Subsequent station
            # references retain the pair's existing collision-aware route.
            if trajectory_seed is None:
                base_ref[0] = seed_base[0] - np.r_[initial_xy, initial_yaw]
                original_base_ref[0] = base_ref[0]
    base_step_max = float(_sk.get("base_step_max_m", .025))
    joint_step_max = float(_sk.get("joint_step_max_deg", 10.))
    yaw_step_max = float(_sk.get("yaw_step_max_deg", 3.))
    seat_kinematics = None                    # scratch 机器人 (站位搜索/落座/固定站位重解共用)
    scratch_arm_idx = None
    _lock_s_f = float(_tr_early.get("acquisition_lock_window_s_before_lifted", .35))
    _span_f = float(_tr_early.get("acquire_freeze_span_s_after_anchor", 2.0))
    _source_spans = []
    if args.acquire_clearance:
        lead = max(1, round(_lock_s_f*fps))
        for close in slow_close:
            opened = next((k for k in slow_open if k > close), n)
            _source_spans.append((max(0, close-lead), close, min(opened-1, close+lead)))
    station_search_errs, station_injected_spans = [], []
    if not args.follow_base_route and _tr_early.get("freeze_base_reference_in_acquire", True):
        _acq_spans = []
        for _w in (plans[0].source_windows if plans else []):
            _a = int(np.searchsorted(frames, _w["acquired"]))
            _l = int(np.searchsorted(frames, _w.get("lifted", _w["acquired"])))
            _acq_spans.append((max(0, _a - int(round(_lock_s_f * fps))), _a, _l))
        if not _acq_spans and execution_seed is None:
            for _rec in registered_windows:
                _a = int(np.searchsorted(frames, _rec["anchor_first"]))
                _e = min(int(np.searchsorted(frames, _rec["anchor_first"] + _span_f * fps)), n - 1)
                _acq_spans.append((max(0, _a - int(round(_lock_s_f * fps))), _a, _e))
        if not _acq_spans:
            _acq_spans = _source_spans
        # Rank candidate stations by the pad error on the hardest acquire rows.
        if _acq_spans and _tr_early.get("search_station_in_acquire", True):
            if seat_kinematics is None:
                seat_kinematics = _build_scene()
                _sk_keys = {joint.get_name(): j for j, joint in enumerate(seat_kinematics[1].get_active_joints())}
                scratch_arm_idx = [_sk_keys[joints[j].get_name()] for j in arm]
            _scratch = seat_kinematics[1]
            _seed_arm = np.asarray(meta.get("ik_initial_arm_seed_rad", q[arm]), float)
            _tol = float(meta.get("base_reference_xy_tolerance_m", .35))
            _tol_yaw = np.radians(float(_sk.get("base_reference_yaw_tolerance_deg", 30.)))
            _grid = [(dx, dy) for dx in np.linspace(-.30, .30, 7) for dy in np.linspace(-.30, .30, 7)]
            for _s, _a, _e in _acq_spans:
                if _e <= _s:
                    continue
                # round8_station_fix: Stage 1 已把 base_reference_se2 在整个抓取尝试段钉成
                # 同一注入站位时, 冻结段直接钉该站位 (lead_stations 时序扭曲不再覆盖注入
                # 站位, 求解器也不再被 pad 权重带回别处 —— round7 diagnosis task1 的 WARP
                # 链)。未钉站位的 pair 原样落入下方网格搜索, 行为不变。
                _inj = original_base_ref[_s:_e + 1]
                if len(_inj) == _e - _s + 1 and float(np.max(np.abs(_inj - _inj[_a - _s]))) < 1e-9:
                    base_ref[_s:_e + 1] = original_base_ref[_a]
                    station_injected_spans.append([int(_s), int(_e)])
                    continue
                _probe_rows = sorted({_a, int(np.argmax(np.linalg.norm(
                    target_p[_s:_e + 1, :2] - base_ref[_a, :2][None, :], axis=1))) + _s,
                    int(np.argmax(target_p[_s:_e + 1, 2])) + _s})
                _ref = base_ref[_a].copy()

                def _station_err(bx, by, byaw):
                    _errs = []
                    for _r in _probe_rows:
                        _sq = _scratch.get_qpos()
                        _sq[scratch_arm_idx] = _seed_arm
                        _scratch.set_root_pose(bp.se2_pose(bx, by, byaw))
                        _scratch.set_qpos(_sq)
                        _lo = limits[:10, 0].copy()
                        _hi = limits[:10, 1].copy()
                        _solved = bp.limit_aware_resolve(
                            _scratch, "right", scratch_arm_idx[:10], _seed_arm[:10], _lo, _hi,
                            w_pos=42., w_ori=2., target=(target_p[_r], target_R[_r]), **posture_cost)
                        _p, _R = bp._gripper_pad_fk(_scratch, "right", scratch_arm_idx[:10], _solved)
                        _errs.append(float(np.linalg.norm(_p - target_p[_r])))
                    return float(np.max(_errs))

                _best = (float("inf"), _ref)
                for _dx, _dy in _grid:
                    _cand = (_ref[0] + _dx, _ref[1] + _dy, _ref[2])
                    if np.hypot(_dx, _dy) > _tol:
                        continue
                    _e_val = _station_err(*_cand)
                    if _e_val < _best[0]:
                        _best = (_e_val, np.array(_cand))
                for _dyaw in (-_tol_yaw / 2, 0.0, _tol_yaw / 2):
                    _cand = (_ref[0], _ref[1], _ref[2] + _dyaw)
                    _e_val = _station_err(*_cand)
                    if _e_val < _best[0]:
                        _best = (_e_val, np.array(_cand))
                base_ref[_s:_e + 1] = _best[1]
                station_search_errs.append(float(_best[0]) * 1000.)
        else:
            for _s, _a, _e in _acq_spans:
                if _e <= _s:
                    continue
                # round7_station_fix: the acquire freeze must pin the Stage-1 injected
                # reachable stance.  base_ref was time-warped by lead_stations (its per-row
                # values now come from np.interp sampling the ramp/route), while
                # original_base_ref still holds the pre-warp pair base_reference_se2 (=
                # the reachable stance on the injected rows).  Pinning to original_base_ref[a]
                # makes the runner stand exactly where Stage 1 searched.  No gate is touched.
                base_ref[_s:_e + 1] = original_base_ref[_a]
    target_p, target_R = pad[:, :3, 3], pad[:, :3, :3]
    # round11 双层连续求解 (第一层站位/底盘): 在接触窗 (registered 或 physics acquire
    # 锚段) 内给求解器提供"持位"参考 —— 计划底盘在这个窗内保持注入站位 (偏移量相对
    # 参考线), 同时把活动半径收紧到小值, 让接近/闭爪/抬升期间底盘基本不动, 只留必要
    # 小补偿。窗外的空载接近段仍按原计划走 (活动半径 = 全局 base_range)。这是求解器
    # 层面的"提前到站", 与执行层 transport_lock 是两条独立路径。
    _hold_on_cfg = bool((shared.get("ik", {}) or {}).get("base_hold_in_acquire", False))
    _hold_radius_m = float((shared.get("ik", {}) or {}).get("base_hold_radius_m", .010))
    _base_hold = None
    _base_range = None
    if _hold_on_cfg and _tr_early.get("freeze_base_reference_in_acquire", True):
        _capture_rows = np.zeros(n, bool)
        _tr_cfg = shared.get("transport", {}) if isinstance(shared, dict) else {}
        _lock_s_row = float(_tr_cfg.get("acquisition_lock_window_s_before_lifted", .35))
        _span_row = float(_tr_cfg.get("acquire_freeze_span_s_after_anchor", 2.0))
        for _rec in registered_windows:
            _a = int(np.searchsorted(frames, _rec["anchor_first"]))
            _e = int(np.searchsorted(frames, _rec["anchor_first"] + _span_row * fps))
            _capture_rows[max(0, _a - int(round(_lock_s_row * fps))):min(_e + 1, n)] = True
        if np.any(_capture_rows):
            # 参考线 (base_ref 在窗内已钉注入站位) 本身即持位目标: 相对参考线偏移=0.
            _range = np.full(n, float(meta.get('base_reference_xy_tolerance_m', .35)))
            _range[_capture_rows] = _hold_radius_m
            _base_hold = np.zeros((n, 2))
            _base_range = _range
    arm_seed = np.asarray(meta.get("ik_initial_arm_seed_rad", q[arm]), dtype=float)
    if execution_seed is not None:
        arm_seed = q[arm].copy()
        arm_seed[:10] = np.clip(seed_arm[0], limits[:10, 0], limits[:10, 1])
    if arm_seed.shape != (len(arm),) or not np.isfinite(arm_seed).all():
        raise ValueError("ik_initial_arm_seed_rad must match the active arm and torso joints")
    # round5: 驻停左手作为随底盘的障碍球传入全身 IK —— 无左手任务的样本右手指规划
    # 期避开闲置左夹爪 (456 round5 自碰 31 帧: 右手指穿过 parked 左夹爪; r6 也有 3 帧)。
    _parked_obs_on = True
    if isinstance(shared, dict):
        _parked_obs_on = bool((shared.get("diagnostics", {}) or {}).get("parked_left_obstacle", True))
    obstacles = None
    w_obs = 0.0
    if _parked_obs_on and not np.any(left_valid):
        _q_saved = robot.get_qpos().copy()
        _root_saved = robot.get_root_pose()
        robot.set_root_pose(bp.se2_pose(base_ref[0, 0], base_ref[0, 1], base_ref[0, 2]))
        _q_obs = _q_saved.copy()
        _q_obs[planar] = base_ref[0]
        robot.set_qpos(_q_obs)
        _obs_rows = []
        for _ln in ("left_gripper_link", "left_gripper_finger_link1", "left_gripper_finger_link2"):
            _lk = robot.find_link_by_name(_ln)
            if _lk is not None:
                _obs_rows.append(np.r_[np.asarray(_lk.entity.get_pose().p, float), 0.045])
        if _obs_rows:
            obstacles = np.asarray(_obs_rows, float).reshape(-1, 4)
            w_obs = 6.0
        robot.set_root_pose(_root_saved)
        robot.set_qpos(_q_saved)
    solve_options = dict(
        ref_yaw=base_ref[:, 2], n_local=int(_sk.get("n_local", 1)), n_rand=int(_sk.get("n_rand", 0)),
        max_nfev=int(_sk.get("max_nfev", 70)),
        base_range=float(meta.get('base_reference_xy_tolerance_m', .35)),
        yaw_max=np.radians(float(meta.get('base_reference_yaw_tolerance_deg',
                                           _sk.get("base_reference_yaw_tolerance_deg", 30.)))),
        base_step_max=base_step_max, joint_step_max=joint_step_max, yaw_step_max=yaw_step_max,
        w_pos=float(_sk.get("w_pos", 42.)), w_ori=w_ori, w_base=w_base,
        w_yaw=float(_sk.get("w_yaw", .8)), w_bcont=float(_sk.get("w_bcont", 4.)),
        w_cont=float(_sk.get("w_cont", 1.5)),
        w_limit=float(_sk.get("w_limit", .5)), w_posture=float(_sk.get("w_posture", .15)),
        acceleration_weight=float(_sk.get("acceleration_weight", .5)),
        q_neutral=np.r_[limits[:6].mean(1), np.zeros(4), q[arm[10:]]],
        initial_seed=np.r_[0., 0., 0., arm_seed], torso_pitch=planning_pitch,
        optimize_continuity=True, secondary_tgt=secondary, hand_task_scales=priority,
        obstacles=obstacles, w_obs=w_obs, obstacles_follow_base=bool(obstacles is not None),
        torso_swing_weight=torso_swing_weight,
        torso_soft_tilt_weight=torso_tilt_weight,
        torso_soft_env=True,
        w_base_hold=float(_sk.get("w_base_hold", 0.)),
        base_hold_profile=_base_hold, base_range_profile=_base_range,
        trend_start_radius=float(_sk.get("trend_start_radius", 0.)),
        trend_discontinuity_mm=float(_sk.get("trend_discontinuity_mm", 30.)),
        window_replan_mm=float(_sk.get("window_replan_mm", 0.)),
        window_replan_len=int(_sk.get("window_replan_len", 0)),
        window_replan_max=int(_sk.get("window_replan_max", 0)),
        window_replan_score_w=float(_sk.get("window_replan_score_w", 1.)))
    head_reference = np.full((n, 5), np.nan)
    measured_head_pose = np.full((n, 4, 4), np.nan)
    measured_head_link = None
    camera_observations = None
    external_camera_sha = None
    if args.head_camera_track is not None:
        from stage0_spatial import load_source_cameras
        source_sha = (_manifest_data.get("source_video_sha256") if manifest.is_file() else None)
        camera_poses, camera_valid, camera_world = load_source_cameras(
            args.head_camera_track, frames, source_sha or meta.get("source_video_sha256"),
            spatial=targets, geometry=meta)
        camera_observations = (camera_poses, camera_valid, camera_world)
        external_camera_sha = hashlib.sha256(args.head_camera_track.read_bytes()).hexdigest()
    elif "head_reference_pose" in targets:
        camera_observations = (targets["head_reference_pose"], targets["head_reference_valid"],
                               bool(targets["head_reference_world"].item()))
    if camera_observations is not None:
        from stage0_spatial import head_ik_reference
        saved_root, saved_q = robot.get_root_pose(), robot.get_qpos()
        robot.set_root_pose(bp.se2_pose(*base_ref[0]))
        # Anchor the registered XY displacement and relative yaw at the robot's neutral camera pose.
        neutral_q = saved_q.copy()
        neutral_q[torso] = 0.
        robot.set_qpos(neutral_q)
        measured_head_link = robot.find_link_by_name("zed_link")
        head = measured_head_link.get_entity_pose().to_transformation_matrix()
        robot.set_root_pose(saved_root)
        robot.set_qpos(saved_q)
        camera_poses, camera_valid, camera_world = camera_observations
        head_reference = head_ik_reference(camera_poses, camera_valid, frames, fps, head, camera_world)
        if not args.no_head_ik and not protect_before_regrasp:
            solve_options["head_reference"] = head_reference
    if args.ik_object_gaze == "whole":
        solve_options["object_gaze_targets"] = reference[:, :3, 3]
    startup = station_plan.get("startup_station") if station_plan is not None else None
    if startup is not None:
        startup_q = np.asarray(startup["q_rad"], float)
        startup_base = np.asarray(startup["base_world_se2"], float) - np.r_[initial_xy, initial_yaw]
        delta = startup_base - base_ref[0]
        pitch = np.abs(lrt.torso_link_pitch(startup_q[6:9]))
        if (startup["joint_names"] != [joints[j].get_name() for j in arm]
                or startup_q.shape != (len(arm),) or not np.isfinite(np.r_[startup_q,delta]).all()
                or np.any(startup_q < limits[:,0]) or np.any(startup_q > limits[:,1])
                or np.any(pitch > planning_pitch + 1e-8)
                or np.linalg.norm(delta[:2]) > .05 or abs(delta[2]) > np.deg2rad(yaw_step_max)
                or fixed_station is not None or execution_seed is not None):
            raise ValueError("Startup station does not fit this route, 50 mm seam or robot envelope")
        rows = max(1, int(np.ceil(np.linalg.norm(delta[:2])/(base_step_max/np.sqrt(2.)))))
        base_ref[:rows] += np.linspace(1., 0., rows + 1)[:-1, None]*delta
        solve_options.pop("initial_seed", None)
        solve_options.update(initial_state=np.r_[np.zeros(3), startup_q], pin_initial_state=True)
    if fixed_station is not None:
        base_ref[:] = fixed_station
        solve_options.update(freeze_base_offsets=True, ref_yaw=base_ref[:, 2])
    if args.follow_base_route:
        solve_options["freeze_base_offsets"] = True
    solve_inputs = (robot, "right", arm, limits, base_ref[:,0], base_ref[:,1],
                    list(zip(target_p,target_R)), target_p, bp.se2_pose, bp._gripper_pad_fk)
    if trajectory_seed is not None:
        trajectory_seed[:, :3] = (plan_base - np.r_[initial_xy, initial_yaw]) - base_ref
    base, q_plan, pos_error, ori_error = lrt.solve_wbc_track(
        *solve_inputs, **solve_options, trajectory_seed=trajectory_seed)
    optimized_motion_rows = 0
    if plans and args.progressive_motion and plans[0].source_windows:
        more_base, more_q, _, _ = lrt.solve_wbc_track(*solve_inputs, **solve_options,
                                                   progressive_body_motion=True)
        original = np.column_stack([base, q_plan])
        proposal = np.column_stack([more_base, more_q])
        steps = np.r_[base_step_max/np.sqrt(2), base_step_max/np.sqrt(2), np.radians(yaw_step_max),
                      np.full(len(arm), np.radians(joint_step_max))]
        joined = protected_transport(frames, plans, fps, original, proposal, steps)
        in_limits = np.all(joined[:,3:] >= limits[:,0]-1e-8) and np.all(joined[:,3:] <= limits[:,1]+1e-8)
        if in_limits:
            q_new = joined[:,3:]
            base_new = joined[:,:3]
            rows = np.flatnonzero(np.any(joined != original, axis=1))
            for k in rows:
                robot.set_root_pose(bp.se2_pose(*base_new[k]))
                p, R = bp._gripper_pad_fk(robot,"right",arm,q_new[k])
                pos_error[k] = 1000*np.linalg.norm(p-target_p[k])
                ori_error[k] = np.rad2deg(Rotation.from_matrix(R@target_R[k].T).magnitude())
                if secondary is not None and secondary[k] is not None:
                    p2, R2 = bp._gripper_pad_fk(robot,"left",arm,q_new[k])
                    goal_p, goal_R = secondary[k]
                    pos_error[k] = max(pos_error[k], 1000*np.linalg.norm(p2-goal_p))
                    ori_error[k] = max(ori_error[k], np.rad2deg(Rotation.from_matrix(R2@goal_R.T).magnitude()))
            base, q_plan = base_new, q_new
            optimized_motion_rows = len(rows)
    if np.max(np.abs(np.diff(base[:, :2], axis=0))) > base_step_max/np.sqrt(2.) + 1e-9:
        raise ValueError("base plan exceeds R1 per-frame travel limit")

    # 第二遍平滑 (shared Stage 2, task 4): 共享默认开启 (shared_stage2_config
    # second_pass.enabled_by_default), 也可用 --two-pass-smooth 显式开启或
    # --no-second-pass 关闭 (保持旧运行 bit 可对照)。只作用于自由段与稳定搬运段,
    # 接触/hold 段一律 bit-identical (保护抓姿与开合时序)。对可平滑行做零相位
    # 对称滑动平均后, 逐帧重算 IK 误差与底盘步长; 若任一硬约束被破坏就**还原该行**,
    # 绝不强迫。
    second_pass_cfg = shared.get("second_pass", {}) if isinstance(shared, dict) else {}
    second_pass_on = (not args.no_second_pass
                      and (args.two_pass_smooth or bool(second_pass_cfg.get("enabled_by_default", False))))
    second_smoothed_rows = 0
    if second_pass_on and plans:
        free_rows = (~plans[0].holder).copy()
        # 稳定搬运: holder 期间底盘步长很小 (物体在持物锚定下缓移) 也可平滑。
        # 先找连续 holder run, 再在 run 内部判断是否"稳定搬运"。
        stable_carry = np.zeros(n, bool)
        if plans[0].holder.any():
            hr = np.r_[False, plans[0].holder, False]
            h_starts = np.flatnonzero(hr[1:] & ~hr[:-1])
            h_ends = np.flatnonzero(hr[:-1] & ~hr[1:])
            for hs, he in zip(h_starts, h_ends):
                runlen = he - hs + 1
                if runlen > 2 and np.max(np.abs(np.diff(base[hs:he+1, :2], axis=0))) < .01:
                    stable_carry[hs:he+1] = True
        smooth_rows = free_rows | stable_carry
        # 已注册窗保护 (task 3): 探针没有确认任何持物/hold 行时 (plans 存在但 holder 全
        # False), 仍把 pair manifest 的已注册抓取窗当"接触保护段"保留 bit-identical ——
        # 二次平滑绝不改写已注册抓取/落座机会的指垫与底盘 (round3 456 全段平滑后把
        # 物体拖走)。物理确认的 holder 行本身已被 stable_carry 逻辑保护; 该退路只额外
        # 保护"无物理确认"运行里的已注册窗。
        if not plans[0].holder.any() and registered_windows:
            # 与 transport 回退共用 approach 窗口 (acquisition_lock_window_s_before_lifted),
            # 这里本地取 shared 配置, 避免依赖定义在更后面的 _lock_s。
            _lock_s_smooth = float(
                shared.get("transport", {}).get("acquisition_lock_window_s_before_lifted", .35))
            _reg_mask = np.zeros(n, bool)
            for _rec in registered_windows:
                a_src = _rec["anchor_first"] - int(round(_lock_s_smooth*fps))
                a_i = int(np.searchsorted(frames, a_src))
                l_i = min(int(np.searchsorted(frames, _rec["anchor_last"])) + 1, n)
                _reg_mask[a_i:l_i] = True
            smooth_rows = smooth_rows & ~_reg_mask
        # 去掉首帧 (接缝/初始条件), 其余连续块整体可平滑
        smooth_rows = smooth_rows & (np.arange(n) > 0)
        if smooth_rows.sum() >= 8 and hasattr(rg, "smooth_traj"):
            kwin = max(5, int(round(float(second_pass_cfg.get("window_s", .20))*playback_fps)) | 1)
            base_s, arm_s = base[:, :2].copy(), q_plan.copy()
            # 连续可平滑 run 逐个平滑 (窗口不跨 hold 边界); 平滑后用零相位滑动平均 +
            # clip_step 把底盘步长压回物理上限 (task 4: 平滑与限速只作用于允许段)。
            sr = np.r_[False, smooth_rows, False]
            starts = np.flatnonzero(sr[1:] & ~sr[:-1])
            ends = np.flatnonzero(sr[:-1] & ~sr[1:])
            for b, e in zip(starts, ends):
                runlen = e - b + 1
                win = min(kwin, runlen if runlen % 2 else runlen - 1)
                if win < 3:
                    continue
                bs = np.asarray(rg.smooth_traj(base[b:e+1, :2], win, 1), float)
                # 限制步长 (允许段内部也可以限速; 首帧接缝保持原位)
                bs = lrt.clip_step(bs, base_step_max/np.sqrt(2.)
                                   * (1. if len(bs) > 3 else .5))
                if len(bs) > 1 and np.max(np.abs(np.diff(bs, axis=0))) <= base_step_max/np.sqrt(2.0)+1e-9:
                    base_s[b:e+1, :2] = bs
                    arm_s[b:e+1] = np.asarray(rg.smooth_traj(q_plan[b:e+1], win, 1), float)
                    second_smoothed_rows += int(runlen)
            # 重算 IK 误差: 只统计可平滑行, 超限则整体回退该行
            bad = False
            for k in np.flatnonzero(smooth_rows):
                robot.set_root_pose(bp.se2_pose(base_s[k, 0], base_s[k, 1], base[k, 2]))
                p, R = bp._gripper_pad_fk(robot, "right", arm, arm_s[k])
                pe = 1000*np.linalg.norm(p-target_p[k])
                if pe > pos_error[k]*8. + 20.:
                    bad = True
                    break
            if not bad:
                base[:, :2], q_plan = base_s, arm_s
                # 接缝限速 (task 3): 自由段平滑后, 与受保护行 (持物/已注册窗) 交界处的
                # 底盘帧间步长可能越限 —— 平滑只改自由段内部, 接缝本身也必须 <= 物理帧
                # 步长上限, 否则 456 "registered 保护 + 平滑自由段" 组合触发 line-478 越限。
                # 仅在平滑被接受后对**已接受**的底盘做一次全局步长钳制 (含受保护行, 不
                # 改写保护行内容, 只把越限的相邻步平移回上限内)。
                _half = base_step_max/np.sqrt(2.)
                _capped = base[:, :2].copy()
                for _k in range(1, n):
                    _d = np.linalg.norm(_capped[_k, :2]-_capped[_k-1, :2])
                    if _d > _half + 1e-9:
                        _capped[_k, :2] = _capped[_k-1, :2] + (_capped[_k, :2]-_capped[_k-1, :2])*(_half/_d)
                base[:, :2] = _capped
    if np.max(np.abs(np.diff(base[:, :2], axis=0))) > base_step_max/np.sqrt(2.) + 1e-9:
        raise ValueError("two-pass smoothing exceeded base travel limit")

    # task 1 (shared Stage 2): 站位筛可行解 → 先锁定首个不可达/几何不适用的指垫目标与
    # 约束, 再改求解器。 纯几何屏幕 on the *planned* pads: 已观测 to 456=9.5mm P95 /
    # ep4=20mm P95 IK 后, 物理零接触的首因是"指垫中心线与物体抓取带不在同一直线上/
    # 高度错位" (ep4: pad 在 F555+ 越过物体中心但抓取带始终在台面, 物体 z 恒 = bench top
    # 0.724; 456: 执行后物体呈现在 pad 前方 0.1-0.7m、pad 低于物体 ~200mm+)。 不改任何
    # pair 内容, 只在 verdict/trace 记录判定, 供 Stage 1 样本证据修正与验收对照。
    _verify0 = shared.get("verification", {}) if isinstance(shared, dict) else {}
    _ga0 = _verify0.get("grasp_alignment", {}) if isinstance(_verify0, dict) else {}
    # round5: 对齐筛按 mesh 中心量 (物体原点不总在网格中心 —— ep4 瓶原点在底面,
    # 原点口径会把每一条已正确对齐的行读成恒定半网格高度的 vertical miss)。
    _obj_center_off = None
    for _od in objects.values():
        try:
            import trimesh
            _mesh_path = asset(package, _od["mesh"])
            if Path(_mesh_path).is_file():
                _obj_center_off = np.asarray(trimesh.load(str(_mesh_path)).bounds.mean(axis=0), float)
                break
        except Exception:
            _obj_center_off = None
    grasp_alignment = lrt.grasp_alignment_report(
        pad, reference, grip, frames,
        finger_half=float(_ga0.get("finger_half_m", .017)),
        z_tol=float(_ga0.get("z_tol_m", .030)),
        object_center_offset=_obj_center_off)
    # task 1 (shared Stage 2): 计划的 IK 可行解筛选 (关节限位裕度 / 帧间关节/底盘/yaw
    # 步长 / 躯干 pitch 包络)。仅在 trace/verdict 记录 (add-only), 不改执行与门控。
    ik_feas = lrt.plan_ik_feasibility_report(
        base, q_plan, limits, pos_error, ori_error, frames,
        torso_pitch=np.radians(pitch_limit),
        joint_step_max_deg=joint_step_max, base_step_max_m=base_step_max, yaw_step_max_deg=yaw_step_max,
        torso_col=6)
    # task 3 (shared Stage 2): 搬运期间保持闭爪 —— holder 行由 planner aperture 钳制;
    # 若源 grip 在 hold 期仍有开大意图, 也绝不松开 (不改变执行, 只留审计记录)。
    hold_open_violation = int(0)
    if plans:
        holder = plans[0].holder
        latched = plans[0].aperture
        for k in np.flatnonzero(holder):
            if float(np.max(grip[k])) > float(latched[k]) + .002:
                hold_open_violation += 1
    base_offset = np.r_[initial_xy, initial_yaw]
    robot.set_root_pose(sapien.Pose())
    if fixed_station is not None:
        np.testing.assert_allclose(base, np.broadcast_to(fixed_station, base.shape), atol=1e-8, rtol=0)
        for idx, value in zip(planar, fixed_station + base_offset):
            joints[idx].set_limits([[float(value), float(value)]])
    q[planar] = base[0] + base_offset
    q[arm], q[fingers] = q_plan[0], grip[0]
    if grip_left is not None and left_valid[0]:
        for j, value in zip(left_fingers, grip_left[0]):
            q[j] = np.clip(value, *joints[j].get_limits()[0])
    if execution_seed is not None:
        q[fingers] = open_width
        # The Stage 0 posture seeds constrained WBC. Initializing again from
        # that seed here discards the executed solution and breaks continuity.
    initial_execution_base = q[planar].copy()
    initial_execution_arm = q[arm].copy()
    robot.set_qpos(q)
    if execution_seed is not None or startup is not None:
        startup_p, startup_R = bp._gripper_pad_fk(robot, "right", arm, q[arm])
        startup_ik = dict(
            source_frame=int(frames[0]),
            position_error_to_execution_target_mm=1000.*float(np.linalg.norm(startup_p-pad[0,:3,3])),
            orientation_error_to_execution_target_deg=float(np.degrees(
                Rotation.from_matrix(startup_R.T @ pad[0,:3,:3]).magnitude())),
            position_error_to_source_mm=1000.*float(np.linalg.norm(startup_p-source_pad[0,:3,3])),
            body_support_clearance_mm=1000.*float(body_support_clearance(
                robot, supports, float(meta.get("support_height_m", .045)))().min()))
    for joint, value in zip(joints, q):
        joint.set_drive_target(float(value))

    coordination = None
    if args.coordinate_release_arms:
        from release_arm_coordination import ReleaseArmCoordination
        coordination_axes = list(arm) + [j for j in left if j not in arm]
        coordination = ReleaseArmCoordination(joints, coordination_axes, q[coordination_axes])

    steps = np.diff(np.floor(np.arange(n+1)*250/playback_fps).astype(int))
    # Explicit source intention, with unchanged physical support qualification.
    gate_targets = targets
    if execution_seed is not None:
        gate_targets = dict(object_ids=object_ids, support_ids=support_ids,
                            grip_states=np.zeros(n), grip=np.zeros_like(grip))
    gate = PairReleaseAdapter(gate_targets, args.stable_support_frames)
    actual_object = np.empty((n, 4, 4))
    object_dynamic = next(c for c in body.get_components() if hasattr(c, "get_linear_velocity"))
    record_issued_drives = bool(args.record_issued_drives)
    issued_drive_joint_names = np.asarray([j.get_name() for j in joints], dtype="U64")
    issued_drive_modes = np.asarray([str(j.get_drive_mode()) for j in joints], dtype="U32")
    if record_issued_drives:
        issued_drive_targets = []
        issued_drive_velocity_targets = []
        issued_drive_stiffness = []
        issued_drive_damping = []
        issued_drive_force_limit = []
        issued_drive_source_row = []
        issued_drive_substep_in_frame = []
        issued_drive_measured_qpos = []
        issued_drive_measured_qvel = []
        issued_drive_measured_object_pose = []
        issued_drive_measured_object_linear_velocity = []
        issued_drive_measured_object_angular_velocity = []
        issued_drive_support_impulse = []
        issued_drive_finger_impulse = []
        issued_drive_left_finger_impulse = []
        issued_drive_support_collision = []
        issued_drive_self_collision = []
        issued_drive_bilateral_contact = []
        initial_robot_qpos = robot.get_qpos().copy()
        initial_robot_qvel = robot.get_qvel().copy()
        initial_object_pose = body.get_pose().to_transformation_matrix().copy()
        initial_object_linear_velocity = np.asarray(object_dynamic.get_linear_velocity()).copy()
        initial_object_angular_velocity = np.asarray(object_dynamic.get_angular_velocity()).copy()
    else:
        issued_drive_targets = issued_drive_velocity_targets = None
        issued_drive_stiffness = issued_drive_damping = issued_drive_force_limit = None
        issued_drive_source_row = issued_drive_substep_in_frame = None
        issued_drive_measured_qpos = issued_drive_measured_qvel = None
        issued_drive_measured_object_pose = None
        issued_drive_measured_object_linear_velocity = issued_drive_measured_object_angular_velocity = None
        issued_drive_support_impulse = issued_drive_finger_impulse = None
        issued_drive_left_finger_impulse = None
        issued_drive_support_collision = issued_drive_self_collision = None
        issued_drive_bilateral_contact = None
        initial_robot_qpos = initial_robot_qvel = initial_object_pose = None
        initial_object_linear_velocity = initial_object_angular_velocity = None
    object_linear_velocity = np.empty((n, 3))
    object_angular_velocity = np.empty((n, 3))
    post_release_contacts = []
    physics_frame_offsets = np.r_[0, np.cumsum(steps)]
    actual_pad = np.empty((n, 4, 4))
    actual_pad_left = np.empty_like(actual_pad) if secondary is not None else None
    left_link = robot.find_link_by_name("left_gripper_link") if secondary is not None else None
    bilateral_substeps = np.zeros(n, dtype=int)
    bilateral_left = np.zeros(n, dtype=int)
    ground_contact = np.zeros(n, dtype=int)
    measured_opening_left = np.zeros(n, bool)
    authorized_left = np.zeros(n, bool)
    support_only_substeps = np.zeros(n, dtype=int)
    held_support_impulse = np.zeros(n)
    support_collision_substeps = np.zeros(n, dtype=int)
    support_collision_links = [set() for _ in range(n)]
    self_collision_substeps = np.zeros(n, dtype=int)
    self_collision_links = [set() for _ in range(n)]
    measured_opening = np.zeros(n, dtype=bool)
    support_impulse = {name: np.zeros(n) for name in supports}
    authorized = np.zeros(n, dtype=bool)
    withdrawal = np.zeros(n, dtype=bool)
    regrasp_contact = np.zeros(n, dtype=bool)
    executed_grip = np.empty((n, 2))
    executed_grip_left = np.full((n, 2), np.nan) if grip_left is not None and secondary is not None else None
    q_actual = np.empty((n, len(joints)))
    commanded_width = float(open_width if execution_seed is not None else np.max(grip[0]))
    trial_start_pad = None
    trial_first_contact = None
    if trial:
        trial_end = min(release_idx - 1, close_idx + max(1, round(2 * _lock_s_f * fps)))
        trial_rows = []
        trial_airborne_pad = None
        trial_airborne_start = None
        trial_airborne_bilateral = True
    grasp_force_threshold_n = mass * 9.81 / (2. * object_dynamic_friction)
    grasp_normal_force_n = np.zeros((n, 2))
    grasp_width_command = closed_width if execution_seed is not None else None
    finger_links = {f"right_gripper_finger_link{i}" for i in (1, 2)}
    right_finger_index = {f"right_gripper_finger_link{i}": i-1 for i in (1, 2)}
    left_finger_index = {f"left_gripper_finger_link{i}": i-1 for i in (1, 2)}
    left_finger_links = set(left_finger_index)
    left_gates = {}
    left_holding = False
    left_contact_steps = 0
    right_holding = False
    right_contact_steps = 0
    left_command = q[left_fingers].copy()
    left_open_reference = None
    robot_links = {link.entity.get_name() for link in robot.get_links()}
    withdrawal_seen = False
    seat_anchor = None
    seat_approach_grasp = None
    seat_correction_grasp = None
    seat_correction_xy = None
    seat_previous_corrected = None
    retreat_origin = None
    measured_seat_pad = None
    measured_seat_rows = np.zeros(n, bool)
    transfer_steps = 0
    seated_stable_steps = 0
    jaw_command = None
    release_started = False
    seat_press_armed = False
    release_slow_rows = np.zeros(n, bool)
    release_stable_steps = np.zeros(n, int)
    release_finger_force_n = np.full(n, 28.)
    release_jaw_targets = np.empty((n, 2))
    release_jaw_request = np.full(n, np.nan)
    release_execute_authorized = np.zeros(n, bool)
    rest_span_m = float(shared.get("verification", {}).get("rest_position_span_mm", 5.))/1000.
    # Keep the existing stability projection while slowing only release actuation.
    stability_horizon_s = .25
    transfer_duration = 1.0
    transfer_count = round(250*transfer_duration)
    release_stroke = (open_width - closed_width if execution_seed is not None
                      else float(np.ptp(grip.max(axis=1))))
    release_jaw_step = release_stroke / transfer_count
    seat_alignment_cos = float(np.cos(np.deg2rad(8.)))
    object_radius = 0.
    if args.settled_release:
        from release_clearance import shape_vertices
        release_vertices = np.concatenate([shape_vertices(sh)
                                           for sh in object_dynamic.get_collision_shapes()])
        object_radius = float(np.linalg.norm(release_vertices, axis=1).max())
        object_height_m = float(np.ptp(release_vertices[:, 2]))
        if object_height_m <= 0.:
            raise ValueError("settled release requires nonzero object collision height")
        # Limit rim displacement from tilt to the configured 5 mm rest-span tolerance.
        seat_alignment_cos = float(np.cos(np.arctan2(rest_span_m, object_height_m)))
    release_open_latched = False
    release_open_width = 0.
    release_open_frame = -1
    release_open_support = ""
    release_open_object = ""
    post_release_grasp_pending = False
    released_grasp_anchor = None
    released_grasp_width = None
    withdrawal_rebase = None
    withdrawal_rejoin_start = -1
    rest_check_start = -1
    rest_before_rejoin_verified = False
    deferred_close = deferred_carry_source = -1
    deferred_approach = deferred_closing = False
    deferred_open_width = 0.
    regrasp_evidence = []
    effective_support_overrides = {}
    terminal_seat_grasp = terminal_seat_xy = None
    terminal_seat_z = None
    terminal_load_rows = []
    guarded_rest_rows = np.zeros(n, dtype=bool)
    guarded_rejoin_rows = np.zeros(n, dtype=bool)
    release_source_tail = getattr(args, "replay_release_source_tail", False)
    release_source_start = release_source_cursor = -1
    release_source_rows = np.full(n, -1, dtype=int)
    release_source_reached = np.zeros(n, dtype=bool)
    release_source_support_lift_m = np.zeros(n)
    open_reference = None
    pad_link = robot.find_link_by_name("right_gripper_link")
    issued_base = np.empty_like(base)
    issued_arm = np.empty_like(q_plan)
    issued_pad = pad.copy()
    right_task_pad = pad.copy()
    seat_wait = np.zeros(n, bool)
    placement_request = np.full(n,-1,int)
    # Authored openings still give a destination when the probe never releases.
    width_change = np.diff(grip.max(axis=1))
    requested_open = set(np.flatnonzero(width_change > .002) + 1)
    requested_close = np.flatnonzero(width_change < -.002) + 1
    if args.acquire_clearance:
        requested_close = np.unique(np.r_[requested_close, slow_close]).astype(int)
        for opened in slow_open:
            k = next((r for r in range(opened, n) if support_ids[r] in supports), None)
            if k is not None:
                requested_open.add(k)
    if execution_seed is not None:
        requested_close, requested_open = np.array([close_idx]), {release_idx}
    scene_supported_reference = reference.copy()
    scene_supported_angle_deg = np.zeros(n, dtype=float)
    scene_supported_pose_rows = np.zeros(n, dtype=bool)
    if requested_open and use_scene_geometry:
        import trimesh
        object_mesh = trimesh.load(str(asset(package, objects[object_id].get("collision_mesh", objects[object_id]["mesh"]))),
                                   force="mesh")
        support_mesh_cache = {}
        origin_support = next((str(name) for name in support_ids if str(name)), "")
        for k in sorted(requested_open):
            if (k >= n or not support_ids[k] or support_ids[k] not in supports
                    or str(support_ids[k]) == origin_support):
                continue
            support_mesh_path = supports[support_ids[k]].get("collision_mesh")
            if not support_mesh_path:
                continue
            if support_mesh_path not in support_mesh_cache:
                support_mesh_cache[support_mesh_path] = trimesh.load(str(support_mesh_path), force="mesh")
            pose, adjustment = _supported_seat_pose(reference[k], object_mesh,
                                                     support_mesh_cache[support_mesh_path])
            scene_supported_reference[k] = pose
            scene_supported_angle_deg[k] = adjustment
            scene_supported_pose_rows[k] = True
    if plans and execution_seed is None:
        requested_open.update(int(np.searchsorted(frames, window["release_intent"]))
                              for window in plans[0].source_windows
                              if window["release_intent"] is not None)
    ahead = max(1, round(.6*playback_fps))
    for k in sorted(requested_open, reverse=True):
        if k < n and support_ids[k]:
            end = n
            for j in range(k+1, n):
                new_grasp = states[j] != states[k] and grip[j].max() < grip[j-1].max()
                if support_ids[j] != support_ids[k] or new_grasp:
                    end = j
                    break
            placement_request[max(1, k-ahead):end] = k
    seat_hold_support = None
    seat_descent = 0.
    seat_descent_mm = np.zeros(n)
    seat_kinematics = None
    base_settled = np.zeros(n, bool)         # 底盘实际到位且静止 (task 2 门控)
    base_delayed = np.zeros(n, bool)         # 底盘滞后导致闭爪/下放被推迟的帧
    # task 2 (shared Stage 2): 运输门控 —— 双指夹稳且**实际离台**后才允许底盘搬运。
    # 平移只在 (a) 首个注册抓取窗之前的接近段自由进行; (b) 一次物理确认持物+离台后
    # 的搬运段进行。抓取/落座 acquire 区间内与"已注册 lifted 但物理尚未确认离台"期间
    # 底盘被钉在到位的站位 (record transport_lock, add-only)。未离台前的计划底盘移动
    # 帧另记 premature_transport。
    _tr = shared.get("transport", {}) if isinstance(shared, dict) else {}
    _lock_s = float(_tr.get("acquisition_lock_window_s_before_lifted", .35))
    _hold_min = int(_tr.get("hold_confirmation_substeps", 12))
    _premature_mm = float(_tr.get("premature_transport_tolerance_mm", 5.))
    _detach_frac = float(_tr.get("detach_support_impulse_fraction", .10))
    # round5: 空爪闭合时同夹爪两指连杆会互相压紧 (ep4 r6 自碰 61 帧)。给闭爪命令一个
    # 机械最小开口下限 (共享配置; 0 关闭), 释放门槛/夹持行为不变。
    _min_width = float((shared.get("gripper", {}) or {}).get("min_commanded_width_m", 0.))
    _detach_frames = int(shared.get("verification", {}).get(
        "stable_support_frames", args.stable_support_frames))
    if _hold_min < 1 or _detach_frames < 1 or not 0 < _detach_frac <= 1:
        raise ValueError("hold and unload thresholds must be positive")
    _detach_run = 0
    acquire_lock = np.zeros(n, bool)
    physics_windows = plans[0].source_windows if plans else []
    if _tr.get("authorize_transport_after_lift", True) and physics_windows:
        lock_from = max(1, int(round(_lock_s*fps)))
        for window in physics_windows:
            lifted = window.get("lifted")
            if lifted is None:
                continue
            acquired = window.get("acquired", lifted)
            a_k = int(np.searchsorted(frames, acquired)) - lock_from
            l_k = int(np.searchsorted(frames, lifted))
            acquire_lock[max(0, a_k):l_k+1] = True
    lock_source = "physics"
    # 已注册窗无物理确认时的公共退路 (shared Stage 2, tasks 2/3): 探针没有确认任何
    # 持物/离台时, 用 pair manifest 的**已注册抓取窗**作为计划层锁窗兜底 —— 整个已注册
    # 抓取机会内底盘不得按计划平移 (round3 456 回归: 手指触摸但物体仍在桌面时底盘把
    # 物体拖走)。物理确认离台后仍按上面的窗统计解锁搬运; 该退路只覆盖"完全无物理确认"
    # 的运行, 且只记录 transport_lock 证据, 不改 pair 内容。
    if not np.any(acquire_lock) and registered_windows and execution_seed is None:
        lock_source = "registered"
        # round5: 锁窗 = 抓取尝试段 (approach+close+lift), 与计划侧 base_ref 冻结
        # 同一跨度 —— anchor_first-lock .. anchor_first+acquire_freeze_span_s。
        # 不再覆盖整条走廊: 抬升确认后 (seg_confirmed) 搬运/落座照常按计划走,
        # 失败的抓取由 holding-unconfirmed 分支继续钉住 (短暂触摸不放行搬运)。
        _span_lock = float(_tr.get("acquire_freeze_span_s_after_anchor", 2.0))
        for _rec in registered_windows:
            a_src = _rec["anchor_first"] - int(round(_lock_s*fps))
            a_i = max(0, int(np.searchsorted(frames, a_src)))
            l_i = min(int(np.searchsorted(frames, _rec["anchor_first"] + _span_lock*fps)), n)
            acquire_lock[a_i:l_i] = True
    source_acquire_row = np.full(n, -1, int)
    if args.acquire_clearance:
        for start, close, _ in _source_spans:
            opened = next((k for k in sorted(requested_open) if k > close), n)
            source_acquire_row[start:opened] = close
        if not np.any(acquire_lock) and np.any(source_acquire_row >= 0):
            acquire_lock = source_acquire_row >= 0
            lock_source = "authored gradual aperture"
    if not np.any(acquire_lock) and len(requested_close):
        lock_source = "aperture"
        lead = max(1, round(_lock_s*fps))
        for row in requested_close:
            acquire_lock[max(0, row-lead):min(n, row+lead+1)] = True
    ever_lifted = False
    lifted_this_grasp = False
    carrying = False
    origin = ""
    origin_height = np.nan
    acquisition_goal = None
    verified_stations = {}
    rehomed_station_rows = np.zeros(n, bool)
    acquisition_station_audit = []
    if args.acquire_clearance and slow_close:
        if seat_kinematics is None:
            seat_kinematics = _build_scene()
            keys = {j.get_name(): k for k, j in enumerate(seat_kinematics[1].get_active_joints())}
            scratch_arm_idx = [keys[joints[j].get_name()] for j in arm]
        scratch = seat_kinematics[1]
        tolerance = float(meta.get("base_reference_xy_tolerance_m", .35))
        for k in slow_close:
            nominal = base[k].copy()
            approach = reference[max(0, k-1)] @ np.linalg.solve(reference[k], pad[k])
            target = (approach[:3, 3], approach[:3, :3])
            seed = q_plan[k, :10]
            def posture_error(station):
                scratch.set_root_pose(bp.se2_pose(*station))
                solved = bp.limit_aware_resolve(
                    scratch, "right", scratch_arm_idx[:10], seed,
                    limits[:10, 0], limits[:10, 1], w_pos=42., w_ori=w_ori, target=target,
                    **posture_cost)
                p0, r0 = bp._gripper_pad_fk(scratch, "right", scratch_arm_idx[:10], solved)
                return float(np.linalg.norm(p0-target[0])), float(Rotation.from_matrix(r0.T@target[1]).magnitude())
            pos, angle = posture_error(nominal)
            chosen, best = nominal, (pos, angle)
            if fixed_station is None and (pos > .02 or angle > np.deg2rad(15.)):
                for dx in np.linspace(-.30, .30, 7):
                    for dy in np.linspace(-.30, .30, 7):
                        if (dx == 0 and dy == 0) or np.hypot(dx,dy) > tolerance:
                            continue
                        station = nominal + [dx, dy, 0.]
                        other = posture_error(station)
                        if other[0]+w_ori/42.*other[1] < best[0]+w_ori/42.*best[1]:
                            chosen, best = station, other
            verified_stations[k] = chosen
            acquisition_station_audit.append(dict(
                source_frame=int(frames[k]), base_offset_xy_m=(chosen[:2]-nominal[:2]).tolist(),
                original_residual_mm=pos*1000, chosen_residual_mm=best[0]*1000,
                original_residual_deg=np.degrees(angle), chosen_residual_deg=np.degrees(best[1])))
    initial_lift_pad = None
    acquisition_grasp = None
    grasp_clearance_m = np.zeros(n)
    close_span_active = -1
    initial_lift_progress = 0.
    initial_lift_rows = np.zeros(n, bool)
    source_close_drive = np.zeros(n, bool)
    _gates_cfg = shared.get("physics_gates", {})
    _lift_clearance_mm = float(_gates_cfg.get("lift_clearance_mm", 0.))
    _lift_hold_mm = float(_gates_cfg.get("lift_hold_mm", 0.))
    if not np.isfinite([_lift_clearance_mm, _lift_hold_mm]).all() or min(_lift_clearance_mm, _lift_hold_mm) < 0:
        raise ValueError("clearance gates must be finite and nonnegative")
    collision_vertices = None
    if _lift_clearance_mm or _lift_hold_mm:
        import trimesh
        object_meta = objects[object_id]
        collision = asset(package, object_meta.get("collision_mesh", object_meta["mesh"]))
        collision_vertices = np.asarray(trimesh.load(str(collision), force="mesh").vertices)
        if not len(collision_vertices) or not np.isfinite(collision_vertices).all():
            raise ValueError(f"invalid clearance collision mesh: {collision}")
    _obj_clearance_mm = np.full(n, np.inf)
    carry_local_clearance_mm = np.full(n, np.nan)
    carry_reference_clearance_mm = np.full(n, np.nan)
    source_local_support = use_scene_geometry and args.carry_path == "source" and not trial
    preserve_carry = getattr(args, "preserve_source_carry_geometry", False) and source_local_support
    local_clearance = (carry_support_clearance(collision_vertices, supports,
                                               float(meta.get("support_height_m", .045)))
                       if (args.carry_path == "reference" or source_local_support) and _lift_hold_mm else None)
    origin_sup = np.full(n, "", dtype=f"U{max(map(len, supports), default=1)}")
    measured_base = np.empty((n+1, 3))
    measured_base[0] = base[0]
    dwell_rows = max(1, round(.1*playback_fps))
    base_step_xy = base_step_max/np.sqrt(2.)
    base_step_yaw = np.deg2rad(yaw_step_max)
    placement_active_rows = np.zeros(n, bool)
    carry_permitted_rows = np.zeros(n, bool)
    release_drive_rows = np.zeros(n, bool)
    release_open_latched_rows = np.zeros(n, bool)
    release_open_reset_rows = np.zeros(n, bool)
    post_release_grasp_window_rows = np.zeros(n, bool)
    withdrawal_rejoin_rows = np.zeros(n, bool)
    carry_lift_correction_mm = np.zeros(n)
    live_carry_anchor = np.full((n, 4, 4), np.nan)
    live_carry_anchor_rows = np.zeros(n, bool)
    carry_plan_replanned_rows = np.zeros(n, bool)
    release_station_trials = []
    station_plan_transitions = []
    other_arrival_grasps = []
    station_plan_active = False
    release_station_xy_injections = []
    carry_anchor = None
    carry_anchor_released = False
    carry_release_row = -1
    same_support_carry = False
    same_support_seat = None
    carry_goal_object = None
    physical_rearm_used = False
    lift_retime_end = -1
    lift_extra_substeps = np.zeros(n, int)
    carry_feedback_extra_substeps = np.zeros(n, int)
    carry_clearance_guard = np.zeros(n, bool)
    carry_corridor_clearance_mm = np.full(n, np.nan)
    carry_lower_rows = 0
    carry_hover_row = -1
    carry_lower_start_row = -1
    carry_destination_base = None
    carry_blocked = False
    carry_block_row = -1
    carry_block_source_frame = -1
    carry_block_reason = None
    carry_safe_rows = 0
    carry_path_seam_mm = np.full(n, np.nan)
    carry_path_seam_deg = np.full(n, np.nan)
    carry_reference_source_frames = np.full(n, -1., dtype=float)
    carry_blocked_rows = np.zeros(n, bool)
    carry_hover_wait_rows = np.zeros(n, bool)
    carry_lower_started_rows = np.zeros(n, bool)
    # round5 分支 transplant 状态: 锁窗内暖启动臂陷分支时, 用几何种子解全新分支作目标
    branch_target = None
    branch_target_row = None
    branch_transplants = 0
    branch_walk_rows = 0
    _geometry_seed = np.asarray(meta.get("ik_initial_arm_seed_rad", q[arm]), float).copy()
    # round8_station_fix: correct pitch projection on the transplant seed
    # SOFT-FIX: 软模式下包络是偏好, 移植种子不做硬投影 (被求解器软代价拉向直立域)。
    prev_acquire_lock = False
    pending_lift_station = None
    pending_lift_rows = np.zeros(n, bool)
    enforce_pick_transport = _tr.get("authorize_transport_after_lift", True) and (
        args.contact_policy or args.acquire_clearance or bool(registered_windows))
    rejoin_active = False
    measured_rejoin_rows = np.zeros(n, bool)
    transport_lock = np.zeros(n, bool)       # 底盘被钉住未按计划平移
    premature_transport = np.zeros(n, bool)  # 未授权运输时的计划底盘大位移帧
    transport_authorized = np.zeros(n, bool)
    transport_confirmed = np.zeros(n, bool)  # round5: 确认持物+离台后的真实搬运行
    fixed_stance_resolved = np.zeros(n, bool)  # round5: 钉住站位上的固定站位臂重解行
    # round11 交互局部降速 (task 5, 公共策略): 在"接近接触 / 闭爪建立夹持 / 抬升 /
    # 下放"各窗内, 把每源帧的臂/底盘命令步长上限乘一个慢速因子, 让物理有更多时间
    # 收敛到实际目标 (减小 cmd->measured 偏差), 窗外平滑恢复。实现为**逐源帧慢速
    # 因子掩码**, 只作用到命令步长 (<joint_step_max / <base_step), 永不放大, 且不改
    # 任何门控数值。源帧与各段仿真耗时记录在结果字段。
    _slow_cfg = shared.get("interaction_slow", {}) if isinstance(shared, dict) else {}
    _slow_on = bool(_slow_cfg.get("enabled", False))
    _slow_factor = float(_slow_cfg.get("factor", .7))
    _slow_ramp = max(1, int(round(float(_slow_cfg.get("ramp_frames", 6.)))))
    _slow_windows = []  # [start_idx, end_idx, label]
    slow_factor_rows = np.ones(n, float)
    if _slow_on and 0. < _slow_factor < 1.:
        _seg_events = []
        for _rec in registered_windows:
            _a = int(np.searchsorted(frames, _rec["anchor_first"]))
            _l = int(np.searchsorted(frames, _rec["anchor_last"]))
            # 接近+闭爪 (approach/acquire) 窗=
            _seg_events.append((max(0, _a - int(round(float(
                (shared.get("transport", {}) or {}).get("acquisition_lock_window_s_before_lifted", .35)) * fps))),
                _l, "approach_close"))
        for _win in (plans[0].source_windows if plans else []):
            _lifted = _win.get("lifted")
            if _lifted is not None:
                _lk = int(np.searchsorted(frames, _lifted))
                _seg_events.append((_lk, min(n, _lk + int(round(.5 * fps))), "lift"))
            _rel = _win.get("release_intent")
            if _rel is not None:
                _rk = int(np.searchsorted(frames, _rel))
                # 下放/落座窗 = release_intent 附近 (目标支撑承重开爪前的放稳段)
                _seg_events.append((max(0, _rk - int(round(.3 * fps))),
                                    min(n, _rk + int(round(.5 * fps))), "lower"))
        for _s, _e, _lab in _seg_events:
            if _e <= _s:
                continue
            _lo = max(0, _s - _slow_ramp)
            _hi = min(n, _e + _slow_ramp)
            for _k in range(_lo, _hi):
                _t = min(1., float(_k - _s + 1) / (_e - _s + 1)) if _k <= _e else 1.
                _w = .5 - .5 * np.cos(min(1., max(0., (_k - _lo) / (_hi - _lo))) * np.pi)
                slow_factor_rows[_k] = min(slow_factor_rows[_k],
                                          1. + (_slow_factor - 1.) * _w if _k <= _e else _slow_factor * (1 - (_k - _e) / _slow_ramp) + (1. - _slow_factor) * 0.)
            slow_factor_rows[_s:_e + 1] = np.minimum(slow_factor_rows[_s:_e + 1], _slow_factor)
            _slow_windows.append([int(frames[_s]), int(frames[_e]), _lab])
    pink_worker = None
    passive_wrist_refit_rows = []
    passive_release_reserves = []
    pink_calls = np.zeros(n, bool)
    original_count = n
    terminal_rows = 0
    tail_budget_s = float(shared.get("verification", {}).get("terminal_seat_budget_s", 0.))
    if not np.isfinite(tail_budget_s) or tail_budget_s < 0:
        raise ValueError("terminal_seat_budget_s must be finite and nonnegative")
    finger_pair_contacts = {tuple(sorted((f"{side}_gripper_finger_link1", f"{side}_gripper_finger_link2")))
                            for side in ("right", "left")}
    for i in row_indices():
        if i == n:
            terminal_support = support_ids[-1]
            terminal_request = placement_request[-1]
            source_hold = int(np.ceil(playback_fps)) + args.stable_support_frames
            if terminal_rows or not tail_budget_s or trial or probe is None or not args.settled_release:
                break
            if terminal_support not in supports or ground_contact[-1]:
                break
            observe_release = (shared.get("verification", {}).get("observe_released_tail", False)
                               and withdrawal_seen and not right_holding and not left_holding
                               and np.any(withdrawal) and release_open_latched_rows[-1])
            continue_seating = (terminal_request >= 0
                                and (execution_seed is None or terminal_support == declared_handoff.get("target_support"))
                                and (execution_seed is not None or n - 1 - terminal_request < source_hold)
                                and right_holding and lifted_this_grasp and bilateral_substeps[-1])
            guarded_release = args.rest_before_source_rejoin and release_open_latched
            if not (observe_release or continue_seating or guarded_release):
                break
            # Keep the live scene, velocities and contact manifold. No extra source observations.
            seconds = min(1., tail_budget_s) if observe_release and not guarded_release else tail_budget_s
            if terminal_transfer:
                # Permit the same contact, unloading, opening and observation
                # phases used by the independent 250 Hz arrival test.
                retreat_speed = rest_span_m/stability_horizon_s
                seconds = max(seconds, 4.*transfer_duration + (object_radius + 2.*rg.PAD_FWD)/retreat_speed)
            terminal_rows = max(1, int(np.ceil(seconds * playback_fps)))
            if release_source_tail and guarded_release and terminal_request >= 0:
                release_source_start = int(terminal_request)
                # Budget a command and its measured follow-through at
                # each waypoint, plus the usual stable-support observation
                # window for clearance detours or final settling.
                terminal_rows += 2 * (original_count - release_source_start) + source_hold

            def extend(*arrays, hold=False):
                return tuple(None if a is None else np.concatenate((
                    a, np.repeat(a[-1:], terminal_rows, axis=0) if hold else
                    np.zeros((terminal_rows, *a.shape[1:]), dtype=a.dtype)
                )) for a in arrays)

            (pad, reference, grip, states, object_ids, support_ids, source_pad,
             pad_left, source_pad_left, grip_left, left_valid,) = extend(
                pad, reference, grip, states, object_ids, support_ids, source_pad,
                pad_left, source_pad_left, grip_left, left_valid, hold=True,
            )
            (base, q_plan, pos_error, ori_error, priority, station_phase,
             head_reference, issued_pad,) = extend(
                base, q_plan, pos_error, ori_error, priority, station_phase,
                head_reference, issued_pad, hold=True,
            )
            (scene_supported_reference, scene_supported_angle_deg,
             scene_supported_pose_rows, approach_clearance_m,) = extend(
                scene_supported_reference, scene_supported_angle_deg,
                scene_supported_pose_rows, approach_clearance_m, hold=True,
            )
            (placement_request, acquire_lock, source_acquire_row,
             slow_factor_rows,) = extend(
                placement_request, acquire_lock, source_acquire_row, slow_factor_rows, hold=True,
            )
            (actual_object, object_linear_velocity, object_angular_velocity,
             actual_pad, actual_pad_left, measured_head_pose, right_task_pad,) = extend(
                actual_object, object_linear_velocity, object_angular_velocity,
                actual_pad, actual_pad_left, measured_head_pose, right_task_pad,
            )
            (q_actual, measured_base, physics_frame_offsets, issued_base,
             issued_arm,) = extend(
                q_actual, measured_base, physics_frame_offsets, issued_base, issued_arm,
            )
            (bilateral_substeps, bilateral_left, ground_contact,
             support_only_substeps, held_support_impulse,) = extend(
                bilateral_substeps, bilateral_left, ground_contact,
                support_only_substeps, held_support_impulse,
            )
            (support_collision_substeps, self_collision_substeps,
             measured_opening, measured_opening_left, authorized,
             authorized_left,) = extend(
                support_collision_substeps, self_collision_substeps, measured_opening,
                measured_opening_left, authorized, authorized_left,
            )
            (withdrawal, regrasp_contact, executed_grip, executed_grip_left, grasp_normal_force_n,) = extend(
                withdrawal, regrasp_contact, executed_grip, executed_grip_left, grasp_normal_force_n,
            )
            (measured_seat_rows, release_slow_rows, release_stable_steps,
             release_finger_force_n, release_jaw_targets, release_jaw_request, release_execute_authorized,) = extend(
                measured_seat_rows, release_slow_rows, release_stable_steps,
                release_finger_force_n, release_jaw_targets, release_jaw_request, release_execute_authorized,
            )
            (seat_wait, seat_descent_mm, base_settled, base_delayed,
             rehomed_station_rows, grasp_clearance_m, initial_lift_rows,
             source_close_drive,) = extend(
                seat_wait, seat_descent_mm, base_settled, base_delayed,
                rehomed_station_rows, grasp_clearance_m, initial_lift_rows,
                source_close_drive,
            )
            (_obj_clearance_mm, carry_local_clearance_mm,
             carry_reference_clearance_mm, origin_sup,) = extend(
                _obj_clearance_mm, carry_local_clearance_mm,
                carry_reference_clearance_mm, origin_sup,
            )
            (placement_active_rows, carry_permitted_rows, release_drive_rows,
             release_open_latched_rows, release_open_reset_rows,) = extend(
                placement_active_rows, carry_permitted_rows, release_drive_rows,
                release_open_latched_rows, release_open_reset_rows,
            )
            (post_release_grasp_window_rows, withdrawal_rejoin_rows,
             carry_lift_correction_mm, live_carry_anchor,) = extend(
                post_release_grasp_window_rows, withdrawal_rejoin_rows,
                carry_lift_correction_mm, live_carry_anchor,
            )
            (live_carry_anchor_rows, carry_plan_replanned_rows,
             lift_extra_substeps, carry_feedback_extra_substeps,
             carry_clearance_guard,) = extend(
                live_carry_anchor_rows, carry_plan_replanned_rows, lift_extra_substeps,
                carry_feedback_extra_substeps, carry_clearance_guard,
            )
            (carry_corridor_clearance_mm, carry_path_seam_mm,
             carry_path_seam_deg, carry_reference_source_frames,) = extend(
                carry_corridor_clearance_mm, carry_path_seam_mm, carry_path_seam_deg,
                carry_reference_source_frames,
            )
            (carry_blocked_rows, carry_hover_wait_rows,
             carry_lower_started_rows, pending_lift_rows, measured_rejoin_rows,) = extend(
                carry_blocked_rows, carry_hover_wait_rows, carry_lower_started_rows,
                pending_lift_rows, measured_rejoin_rows,
            )
            (transport_lock, premature_transport, transport_authorized,
             transport_confirmed, fixed_stance_resolved, pink_calls,) = extend(
                transport_lock, premature_transport, transport_authorized,
                transport_confirmed, fixed_stance_resolved, pink_calls,
            )
            (guarded_rest_rows, guarded_rejoin_rows, release_source_reached,
             release_source_support_lift_m) = extend(
                guarded_rest_rows, guarded_rejoin_rows, release_source_reached,
                release_source_support_lift_m)
            release_source_rows = np.r_[release_source_rows, np.full(terminal_rows, -1, dtype=int)]
            for name, impulses in support_impulse.items():
                support_impulse[name], = extend(impulses)
            support_collision_links.extend(set() for _ in range(terminal_rows))
            self_collision_links.extend(set() for _ in range(terminal_rows))
            for plan in plans:
                plan.holder, plan.aperture, plan.measured_anchor, plan.command_anchor = extend(
                    plan.holder, plan.aperture, plan.measured_anchor, plan.command_anchor, hold=True
                )
            gate.targets = dict(object_ids=object_ids, support_ids=support_ids,
                                grip_states=states, grip=grip)
            frames = np.r_[frames, frames[-1] + np.arange(1, terminal_rows + 1)]
            steps = np.r_[steps, np.diff(np.floor(
                np.arange(n, n + terminal_rows + 1) * 250 / playback_fps).astype(int))]
            n += terminal_rows
            target_p, target_R = pad[:, :3, 3], pad[:, :3, :3]
            # Continue the destination interaction only. No grasp can be
            # inferred from duplicated terminal source observations.
            placement_request[i:] = terminal_request
            acquire_lock[i:] = False
            source_acquire_row[i:] = -1
            seat_press_armed = True
        terminal = i >= original_count
        substeps = steps[i]
        if deferred_approach and lifted_this_grasp:
            deferred_close = -1
            deferred_approach = deferred_closing = False
        support = support_ids[i]
        terminal_transfer_row = terminal_transfer and terminal
        if deferred_close >= 0:
            support = release_open_support
            if support != support_ids[i]:
                effective_support_overrides[i] = support
        finger_contacts = set()
        frame_load = {name: 0. for name in supports}
        signed_release_support = 0.
        frame_support_height = {name: -np.inf for name in supports}
        previous_base = issued_base[i-1] if i else base[i]
        previous_arm = issued_arm[i-1] if i else q_plan[i]
        previous_load = support_fraction*mass*9.81*steps[i-1]/250 if i else 0.
        history = measured_base[max(0, i-dwell_rows):i+1]
        same_support_placement = same_support_carry and placement_request[i] == carry_release_row
        carry_lower_active = ((carry_lower_start_row >= 0 and i >= carry_lower_start_row)
                              or same_support_placement)
        carry_lower_settled = bool(carry_lower_active and carry_destination_base is not None
                                   and station_ready(history, previous_base, carry_destination_base,
                                                     base_step_xy, base_step_yaw))
        prev_contact = bool(i and right_contact_steps >= _hold_min and not ground_contact[i-1])
        unloaded = bool(prev_contact and origin and all(
            load[i-1] < _detach_frac*previous_load for load in support_impulse.values()))
        _detach_run = _detach_run + 1 if unloaded else 0
        clearance = _obj_clearance_mm[i-1] if i and origin_sup[i-1] == origin else np.inf
        clearance_known = np.isfinite(clearance)
        hold_clearance = (carry_local_clearance_mm[i-1]
                          if local_clearance is not None and i and lifted_this_grasp
                          and (not source_local_support or carry_anchor is not None) else clearance)
        if (args.carry_path == "reference" and carry_anchor is not None and i
                and hold_clearance < _lift_hold_mm and not carry_blocked):
            carry_blocked = True
            carry_block_source_frame = int(frames[i-1])
            carry_block_reason = "measured_local_clearance"
        if (args.carry_path == "reference" and carry_block_row >= 0 and i >= carry_block_row
                and not carry_blocked):
            carry_blocked = True
            carry_block_source_frame = int(frames[carry_block_row])
            carry_block_reason = "reference_local_clearance"
        lift_gap = hold_clearance if source_local_support and carry_anchor is not None else clearance
        lift_ok = not _lift_clearance_mm or (np.isfinite(lift_gap) and lift_gap >= _lift_clearance_mm)
        hold_ok = not _lift_hold_mm or (np.isfinite(hold_clearance) and hold_clearance >= _lift_hold_mm)
        carrying = bool(unloaded and not carry_blocked and (hold_ok or carry_lower_settled) and (
            carrying or (_detach_run >= _detach_frames and lift_ok)))
        if args.smooth_lift and not lifted_this_grasp and (_detach_run == 1 or carrying):
            # Begin slowing on physical unload, before the consecutive lift gate can authorize travel.
            lift_retime_end = i + max(1, round(.25*playback_fps))
        if trial and (carrying or i > trial_end):
            self_hit = any(a.rsplit("finger_link", 1)[0] != b.rsplit("finger_link", 1)[0]
                           or "finger_link" not in a or "finger_link" not in b
                           for contacts in self_collision_links[:i] for a, b in contacts)
            slip = max([row["grasp_slip_mm"] for row in trial_rows if row["grasp_slip_mm"] is not None],
                       default=0.)
            support_hit = bool(support_collision_substeps[:i].any())
            seating = max((row["seating_slip_mm"] for row in trial_rows
                           if row["seating_slip_mm"] is not None), default=0.)
            airborne = max((row["airborne_slip_mm"] for row in trial_rows
                            if row["airborne_slip_mm"] is not None), default=0.)
            seating_allowance = 1000.*(open_width-closed_width)
            return {"pass": bool(carrying and not support_hit and not self_hit
                                 and trial_first_contact is not None and trial_airborne_start is not None
                                 and trial_airborne_bilateral
                                 and seating <= seating_allowance and airborne <= 1000*rest_span_m),
                    "maximum_seating_slip_mm": seating,
                    "maximum_airborne_slip_mm": airborne,
                    "seating_allowance_mm": seating_allowance,
                    "airborne_slip_limit_mm": 1000*rest_span_m,
                    "first_airborne_frame": trial_airborne_start,
                    "airborne_bilateral": bool(trial_airborne_bilateral),
                    "lift_confirmed": bool(carrying), "support_collision": support_hit,
                    "self_collision": self_hit, "first_bilateral_frame": trial_first_contact,
                    "maximum_grasp_slip_mm": slip,
                    "maximum_clearance_mm": float(np.max(_obj_clearance_mm[:i][
                        np.isfinite(_obj_clearance_mm[:i])], initial=0.)),
                    "source_frames_simulated": i, "frames": trial_rows}
        if args.auto_grasp and candidate is None:
            carrying = False
        lifted_this_grasp |= carrying
        ever_lifted |= carrying

        probe_requests_carry = bool(plans and plans[0].holder[i])
        blocked_carry = (right_holding or probe_requests_carry) and not carrying
        placement_candidate = bool(not carry_blocked and (not blocked_carry or carry_lower_active)
                                   and right_holding and lifted_this_grasp
                                   and placement_request[i] >= 0
                                   and support_ids[placement_request[i]] == support)
        if terminal:
            placement_candidate = bool(not withdrawal_seen and right_holding and lifted_this_grasp)
        acquiring = bool(acquire_lock[i] and not lifted_this_grasp and not placement_candidate)
        close_row = source_acquire_row[i]
        if (close_row < 0 and close_span_active >= 0 and initial_lift_pad is not None
                and pending_lift_station is not None and not lifted_this_grasp):
            # A source-time opening can arrive while the physical lift is still
            # unconfirmed. Keep the initial trial at its station.
            close_row = close_span_active
        if deferred_close >= 0:
            close_row = (deferred_close if deferred_approach or (
                i >= deferred_close and withdrawal_seen and rest_before_rejoin_verified) else -1)
        staged_acquire = bool(args.acquire_clearance and close_row >= 0 and not lifted_this_grasp)
        same_support_regrasp = bool(
            staged_acquire and (withdrawal_seen or deferred_approach)
            and released_grasp_anchor is not None
            and any(w.get("same_support") and w["first"] > release_open_frame
                    and w["first"] <= frames[close_row] <= w["last"]
                    for w in declared_regrasp_windows)
            and object_ids[close_row] == release_open_object
            and support_ids[close_row] == release_open_support)
        if staged_acquire:
            if close_row != close_span_active:
                initial_lift_pad = None
                acquisition_grasp = None
                initial_lift_progress = 0.
                close_span_active = close_row
            if same_support_regrasp:
                acquisition_goal = previous_base.copy()
                if pending_lift_station is not None:
                    pending_lift_station = acquisition_goal.copy()
            else:
                acquisition_goal = verified_stations.get(close_row, base[close_row])
            rehomed = not np.array_equal(acquisition_goal, base[close_row])
            rehomed_station_rows[i] = rehomed
            acquiring = True
        elif acquiring and not prev_acquire_lock:
            acquisition_goal = base[i].copy()
        prev_acquire_lock = acquiring
        if lifted_this_grasp:
            pending_lift_station = None
        elif enforce_pick_transport and acquiring and pending_lift_station is None:
            starts_window = acquire_lock[i] and (i == 0 or not acquire_lock[i-1])
            starts_close = staged_acquire and (i == 0 or close_row != source_acquire_row[i-1])
            if starts_window or starts_close:
                pending_lift_station = acquisition_goal.copy()
        pending_lift_rows[i] = pending_lift_station is not None
        goal = base[i]
        if placement_candidate:
            goal = (carry_destination_base if carry_destination_base is not None
                    else base[placement_request[i]])
        elif pending_lift_rows[i]:
            # The source clock can pass the attempted grasp without a live lift.
            # Finish approaching this station, but do not advance to the next one.
            goal = pending_lift_station
        elif acquiring:
            goal = acquisition_goal
        if fixed_station is not None:
            goal = fixed_station
        if deferred_close >= 0:
            goal = previous_base
        base_settled[i] = station_ready(history, previous_base, goal, base_step_xy, base_step_yaw)
        placing = bool(placement_candidate and base_settled[i])
        placement_active_rows[i] = placing
        carry_station_ready = bool(carry_anchor is not None and carry_lower_start_row < 0
                                   and carry_hover_row >= 0 and i >= carry_hover_row
                                   and carry_destination_base is not None
                                   and station_ready(history, previous_base, carry_destination_base,
                                                     base_step_xy, base_step_yaw))
        base_delayed[i] = (acquiring or placement_candidate) and not base_settled[i]

        transport_lock[i] = (
            ((acquiring or pending_lift_rows[i] or placing) and base_settled[i]) or blocked_carry
        )
        carry_permitted_rows[i] = carrying and not transport_lock[i]
        carry_blocked_rows[i] = carry_blocked
        if not terminal and carry_release_row < 0 and carry_permitted_rows[i] and i:
            release_candidates = [int(k) for k in sorted(requested_open)
                                  if (k > i or execution_seed is not None)
                                  and support_ids[k] in supports]
            if not release_candidates:
                # Keep the physical trace and hold the last safe command.
                # Neither transport nor opening is authorized without a release cue.
                carry_blocked = blocked_carry = True
                carry_blocked_rows[i] = transport_lock[i] = True
                carry_permitted_rows[i] = False
                carry_block_source_frame = int(frames[i])
                carry_block_reason = "missing_future_release_cue"
                print(f"[carry] Blocked at F{frames[i]}: no future release cue on a destination support", flush=True)
            else:
                carry_release_row = release_candidates[0]
                # A common support still requires independent contact and load verification.
                same_support_carry = support_ids[carry_release_row] == origin and not args.acquire_clearance
                if same_support_carry:
                    carry_destination_base = base[carry_release_row].copy()
        if (not terminal and carry_anchor is None and not same_support_carry
                and carry_release_row >= 0 and carry_permitted_rows[i] and i):
            available = carry_release_row-i+1
            if available < 2 or collision_vertices is None or not np.isfinite(origin_height):
                raise ValueError("confirmed carry lacks a finite destination or measured origin geometry")
            start_object = actual_object[i-1].copy()
            carry_anchor = np.linalg.solve(start_object, actual_pad[i-1])
            raw_goal_object = reference[carry_release_row].copy()
            goal_object = scene_supported_reference[carry_release_row].copy()
            carry_goal_object = goal_object.copy()
            goal_bottom = float(np.min(collision_vertices @ goal_object[2, :3])) + goal_object[2, 3]
            safe_bottom = float(origin_height) + _lift_clearance_mm/1000.
            local_source = local_clearance if source_local_support else None
            lower_distance = (max(0., _lift_clearance_mm - local_source(goal_object)) / 1000.
                              if local_source is not None else max(0., safe_bottom-goal_bottom))
            travel_distance = float(np.linalg.norm(goal_object[:2, 3]-start_object[:2, 3]))
            lower_rows = int(np.ceil(available*lower_distance/max(1e-9, travel_distance+lower_distance)))
            lower_rows = min(available-1, max(1, lower_rows))
            travel_rows = available-lower_rows
            carry_lower_rows = lower_rows
            start_bottom = float(np.min(collision_vertices @ start_object[2, :3])) + start_object[2, 3]
            hover_object = goal_object.copy()
            hover_object[2, 3] = start_bottom-float(np.min(collision_vertices @ hover_object[2, :3]))
            if local_source is not None:
                hover_object[2, 3] = goal_object[2, 3] + lower_distance
            start_base = previous_base.copy()
            goal_base = start_base.copy()
            base_world_xy = start_base[:2] + base_offset[:2]
            goal_base[:2] = goal_object[:2, 3] + (base_world_xy-start_object[:2, 3]) - base_offset[:2]
            if args.release_station_view:
                from r1_head_view import outside_view
                probe_scene, station_robot = _build_scene()
                indices = {j.get_name(): k for k, j in enumerate(station_robot.get_active_joints())}
                chain = [indices[joints[k].get_name()] for k in arm[:10]]
                clearance = body_support_clearance(station_robot, supports, float(meta.get("support_height_m", .045)))
                target = goal_object @ carry_anchor
                half_yaw = np.deg2rad(float(_sk.get("base_reference_yaw_tolerance_deg", 30.))) / 2
                candidates = []
                for delta in (0., -half_yaw, half_yaw):
                    station_robot.set_root_pose(bp.se2_pose(*goal_base[:2], goal_base[2] + delta))
                    solved = bp.limit_aware_resolve(station_robot, "right", chain, previous_arm[:10],
                        limits[:10, 0], limits[:10, 1], w_pos=42., w_ori=2.,
                        target=(target[:3, 3], target[:3, :3]), **posture_cost)
                    pos, rot = bp._gripper_pad_fk(station_robot, "right", chain, solved)
                    head = station_robot.find_link_by_name("zed_link").get_entity_pose().to_transformation_matrix()
                    ray = head[:3, :3].T @ (goal_object[:3, 3] - head[:3, 3])
                    reach = 42. * np.linalg.norm(pos-target[:3, 3]) + 2. * np.linalg.norm(rot-target[:3, :3])
                    view = np.linalg.norm(outside_view(ray / max(1e-9, np.linalg.norm(ray))))
                    candidates.append(dict(yaw_delta_rad=float(delta), reach_cost=float(reach),
                                           view_cost=float(view), clearance_m=float(clearance().min()),
                                           T_world_head_optical=head.tolist()))
                baseline = chosen = candidates[0]
                for candidate in candidates[1:]:
                    if (candidate["clearance_m"] >= 0 and candidate["reach_cost"] <= baseline["reach_cost"]
                            and candidate["view_cost"] < chosen["view_cost"]):
                        chosen = candidate
                goal_base[2] += chosen["yaw_delta_rad"]
                release_station_trials.append(dict(source_frame=int(frames[i]), candidates=candidates,
                                                   goal_source_frame=int(frames[carry_release_row]),
                                                   goal_center_world_m=goal_object[:3, 3].tolist(),
                                                   selected_delta_rad=chosen["yaw_delta_rad"]))
            if args.carry_path == "reference":
                source_objects = reference[i:carry_release_row+1].copy()
                if local_clearance is None:
                    bad = np.empty(0, dtype=int)
                else:
                    previous_objects = np.concatenate((start_object[None], source_objects[:-1]))
                    clearance_mm = np.array([local_clearance(pose, previous)
                                             for pose, previous in zip(source_objects, previous_objects)])
                    carry_reference_clearance_mm[i:carry_release_row+1] = clearance_mm
                    bad = np.flatnonzero(clearance_mm < _lift_hold_mm)
                carry_safe_rows = int(bad[0]) if len(bad) else available
                if carry_safe_rows:
                    carry_path_seam_mm[i] = np.linalg.norm(source_objects[0, :3, 3]-start_object[:3, 3])*1000.
                    carry_path_seam_deg[i] = np.degrees((Rotation.from_matrix(
                        start_object[:3, :3]).inv()*Rotation.from_matrix(source_objects[0, :3, :3])).magnitude())
                    carry_reference_source_frames[i:i+carry_safe_rows] = frames[i:i+carry_safe_rows]
                if carry_safe_rows < available:
                    carry_block_row = i + carry_safe_rows
                    carry_block_source_frame = int(frames[carry_block_row])
                source_pad_targets = source_objects @ carry_anchor
                safe_pose = actual_pad[i-1].copy() if not carry_safe_rows else source_pad_targets[carry_safe_rows-1]
                carry_pad = np.repeat(safe_pose[None, :, :], n-i, axis=0)
                carry_pad[:carry_safe_rows] = source_pad_targets[:carry_safe_rows]
                carry_base = np.repeat(start_base[None, :], n-i, axis=0)
                if carry_safe_rows:
                    carry_base[:carry_safe_rows, :2] = (start_base[None, :2]
                        + source_objects[:carry_safe_rows, :2, 3]-start_object[None, :2, 3])
                    carry_base[:carry_safe_rows, 2] = start_base[2]
                    carry_base[carry_safe_rows:] = carry_base[carry_safe_rows-1]
                carry_destination_base = carry_base[max(0, carry_safe_rows-1)].copy()
                carry_hover_row = -1
                carry_lower_rows = 0
                print(f"Frozen object path reaches first { _lift_hold_mm:.0f} mm hold violation "
                      f"at F{carry_block_source_frame}; safely hold previous source target")
            else:
                # Delaying contact in simulation must not skip the source
                # waypoints around the obstacle at the start of the transfer.
                carry_source_start = deferred_carry_source if deferred_carry_source >= 0 else i-1
                deferred_carry_source = -1
                object_targets, pad_targets, base_targets = anchored_carry_reference(
                    start_object, hover_object, carry_anchor, start_base, goal_base,
                    collision_vertices, float(origin_height), _lift_clearance_mm,
                    travel_rows, lower_rows,
                    source_objects=reference[carry_source_start:carry_release_row+1] if args.carry_path == "source" else None,
                    local_clearance=local_source,
                    source_base=(original_base_ref[carry_source_start:carry_release_row+1]
                                 if args.follow_base_route and args.carry_path == "source" else None),
                    preserve_source_geometry=preserve_carry,
                    local_height_step_m=(base_step_xy if preserve_carry
                                         and getattr(args, "local_source_carry_height", False) else None))
                if len(object_targets) != available:
                    raise ValueError("anchored carry reference does not align with the authored release row")
                carry_path_seam_mm[i] = np.linalg.norm(object_targets[0, :3, 3]-start_object[:3, 3])*1000.
                carry_path_seam_deg[i] = np.degrees((Rotation.from_matrix(
                    start_object[:3, :3]).inv()*Rotation.from_matrix(object_targets[0, :3, :3])).magnitude())
                if args.carry_path == "source":
                    source_rows = frames[carry_source_start:carry_release_row+1]
                    carry_reference_source_frames[i:i+travel_rows] = np.interp(
                        source_carry_phase(travel_rows), np.linspace(0., 1., len(source_rows)), source_rows)
                    carry_reference_source_frames[i+travel_rows:i+available] = frames[carry_release_row]
                else:
                    carry_reference_source_frames[i:i+available] = np.linspace(
                        frames[i-1], frames[carry_release_row], available)
                carry_pad = np.repeat(pad_targets[-1][None, :, :], n-i, axis=0)
                carry_pad[:available] = pad_targets
                carry_hover_row = i + travel_rows
                # Preserve the routed destination throughout the release tail.
                final_base = base_targets[-1] if args.follow_base_route else goal_base
                carry_base = np.repeat(final_base[None, :], n-i, axis=0)
                carry_base[:available] = base_targets
            station_plan_active = bool(station_plan is not None and not station_plan.get("posture_only")
                                       and support_ids[carry_release_row] == station_plan["support_id"])
            if station_plan_active:
                carry_base, offset, station_ramp = retarget_station(
                    carry_base, travel_rows, station_goal_world - base_offset,
                    by_distance=getattr(args, "distance_ramped_station", False))
                if (np.linalg.norm(offset[:2]) > solve_options["base_range"] + 1e-9
                        or abs(offset[2]) > solve_options["yaw_max"] + 1e-9):
                    raise ValueError("Screened station lies outside the authorized route adjustment")
                station_plan_transitions.append(dict(start_control_row=i,
                    arrival_target_control_row=i + travel_rows - 1, support_id=str(support_ids[carry_release_row]),
                    requested_world_se2=station_goal_world.tolist(), source_route_offset_m_rad=offset.tolist()))
            if args.release_station_xy_offset_m is not None:
                offset = np.asarray(args.release_station_xy_offset_m, float)
                if travel_rows < 1:
                    raise ValueError("release station XY shift needs at least one carry row")
                progress = np.arange(1, travel_rows+1, dtype=float) / travel_rows
                carry_base[:travel_rows, :2] += progress[:, None] * offset
                carry_base[travel_rows:] = carry_base[travel_rows-1]
                release_station_xy_injections.append(dict(
                    source_frame=int(frames[i]),
                    station_source_frame=int(frames[i+travel_rows-1]),
                    release_source_frame=int(frames[carry_release_row]),
                    offset_world_xy_m=offset.tolist(),
                    ramp_rows=int(travel_rows)))
                print(f"Release station XY offset {offset.tolist()} m ramped across {travel_rows} carry rows "
                      f"to F{frames[i+travel_rows-1]}")
            if fixed_station is not None:
                carry_base[:] = fixed_station
            carry_scene, carry_robot = _build_scene()
            carry_joint_map = {joint.get_name(): j for j, joint in enumerate(carry_robot.get_active_joints())}
            carry_arm = [carry_joint_map[joints[j].get_name()] for j in arm]
            carry_options = dict(solve_options)
            if station_plan_active:
                carry_options["torso_reference"] = previous_arm[6:10] + station_ramp[:, None] * (carry_station_torso - previous_arm[6:10])
            if args.ik_object_gaze == "whole":
                carry_options["object_gaze_targets"] = reference[i:, :3, 3]
            elif args.ik_object_gaze in ("carry", "carry-frustum"):
                # Use the carried object's planned pose, recovered from the measured grasp.
                # Keep the approach, lowering and release solves on the baseline objective.
                count = carry_safe_rows if args.carry_path == "reference" else travel_rows
                gaze = np.full((n-i, 3), np.nan)
                gaze[:count] = (carry_pad[:count] @ np.linalg.inv(carry_anchor))[:, :3, 3]
                carry_options["object_gaze_targets"] = gaze
                carry_options["gaze_frustum"] = args.ik_object_gaze == "carry-frustum"
            carry_options.pop("initial_seed", None)
            carry_options.pop("pin_initial_state", None)
            carry_options["ref_yaw"] = carry_base[:, 2]
            carry_options["initial_state"] = np.r_[
                previous_base[:2]-carry_base[0, :2],
                np.arctan2(np.sin(previous_base[2]-carry_base[0, 2]),
                           np.cos(previous_base[2]-carry_base[0, 2])), previous_arm]
            for key in ("hand_task_scales", "secondary_tgt", "base_hold_profile", "base_range_profile", "head_reference"):
                if carry_options.get(key) is not None:
                    carry_options[key] = carry_options[key][i:]
            if camera_observations is not None and not args.no_head_ik and (
                    not protect_before_regrasp or regrasp_contact[:i].any()):
                # Keep camera supervision on the same authored action clock
                # as the object/base route during delayed recovery.
                camera_clock = frames[i:].astype(float)
                if args.carry_path == "source":
                    camera_clock[:available] = carry_reference_source_frames[i:i+available]
                carry_options["head_reference"] = np.column_stack([
                    np.interp(camera_clock, frames, axis) for axis in head_reference.T])
            carry_inputs = (carry_robot, "right", carry_arm, limits,
                            carry_base[:, 0], carry_base[:, 1],
                            list(zip(carry_pad[:, :3, 3], carry_pad[:, :3, :3])),
                            carry_pad[:, :3, 3], bp.se2_pose, bp._gripper_pad_fk)
            if args.carry_corridor:
                corridor = body_support_clearance(carry_robot, supports, float(meta.get("support_height_m", .045)))
                carry_options.update(body_clearance=corridor, escape_n=0)
            carry_solved_base, carry_solved_arm, carry_pos_error, carry_ori_error = lrt.solve_wbc_track(
                *carry_inputs, **carry_options)
            if args.carry_corridor:
                # Check the interpolated joint/base state as well as each solved endpoint.
                carry_base_prev, carry_q_prev = previous_base, previous_arm
                for row in range(i, i + travel_rows):
                    k = row - i
                    base_next, q_next = carry_solved_base[k], carry_solved_arm[k]
                    swept = []
                    for u in (.5, 1.):
                        carry_robot.set_root_pose(bp.se2_pose(*(carry_base_prev + u*(base_next-carry_base_prev))))
                        bp._gripper_pad_fk(carry_robot, "right", carry_arm, carry_q_prev + u*(q_next-carry_q_prev))
                        swept.append(corridor().min())
                    carry_corridor_clearance_mm[row] = min(swept) * 1000.
                    carry_base_prev, carry_q_prev = base_next, q_next
            base_history = np.vstack((previous_base[None, :], carry_solved_base))
            arm_history = np.vstack((previous_arm[None, :], carry_solved_arm))
            base_steps = np.linalg.norm(np.diff(base_history[:, :2], axis=0), axis=1)
            yaw_steps = np.abs(np.arctan2(np.sin(np.diff(base_history[:, 2])),
                                         np.cos(np.diff(base_history[:, 2]))))
            joint_steps = np.max(np.abs(np.diff(arm_history, axis=0)), axis=1)
            if (np.any(base_steps > base_step_max+1e-6)
                    or np.any(yaw_steps > np.deg2rad(yaw_step_max)+1e-6)
                    or np.any(joint_steps > np.deg2rad(joint_step_max)+1e-6)):
                raise ValueError("anchored carry WBC exceeded an adjacent-row command limit: "
                                 f"XY {base_steps.max():.4f} m, yaw {np.rad2deg(yaw_steps.max()):.3f} deg, "
                                 f"joints {np.rad2deg(joint_steps.max()):.3f} deg")
            pad[i:] = carry_pad
            target_p, target_R = pad[:, :3, 3], pad[:, :3, :3]
            base[i:] = carry_solved_base
            if args.carry_path != "reference":
                carry_destination_base = carry_solved_base[travel_rows-1].copy()
                base[carry_hover_row:] = carry_destination_base
            else:
                carry_destination_base = carry_solved_base[max(0, carry_safe_rows-1)].copy()
                if carry_block_row >= 0:
                    base[carry_block_row:] = carry_destination_base
            if release_station_xy_injections:
                release_station_xy_injections[-1]["planned_station_base_se2"] = carry_destination_base.tolist()
            if station_plan_active:
                station_plan_transitions[-1]["planned_world_se2"] = (carry_destination_base + base_offset).tolist()
            q_plan[i:] = carry_solved_arm
            pos_error[i:] = carry_pos_error
            ori_error[i:] = carry_ori_error
            carry_plan_replanned_rows[i:] = True
            print(f"Live carry WBC [{args.carry_path}] latched at {frames[i]} for {frames[carry_release_row]}: "
                  f"{travel_rows} travel + {lower_rows} lower rows, base net "
                  f"{np.linalg.norm(carry_solved_base[-1, :2]-previous_base[:2]):.3f} m")
        if (not terminal and args.carry_path != "reference" and carry_station_ready
                and carrying and np.isfinite(hold_clearance) and hold_clearance >= _lift_hold_mm
                and carry_lower_rows >= 2 and n-i >= carry_lower_rows):
            lower_count = carry_lower_rows
            lower_travel_rows = min(5, lower_count-1)
            lower_origin_top = float(origin_height)
            if source_local_support and local_clearance is not None:
                current = actual_object[i-1]
                current_bottom = current[2, 3] + np.min(collision_vertices @ current[2, :3])
                lower_origin_top = current_bottom - local_clearance(current) / 1000.
                # Divide the remaining rows between horizontal/orientation alignment
                # and vertical descent using the actual held hull at this station.
                goal_hull = collision_vertices @ carry_goal_object[:3, :3].T + carry_goal_object[:3, 3]
                hover_hull = goal_hull.copy()
                descent = current_bottom - goal_hull[:, 2].min()
                hover_hull[:, 2] += descent
                current_hull = collision_vertices @ current[:3, :3].T + current[:3, 3]
                align_distance = np.linalg.norm(hover_hull-current_hull, axis=1).max()
                total_distance = align_distance + abs(descent)
                lower_travel_rows = int(np.clip(
                    np.ceil(lower_count * align_distance / max(total_distance, 1e-12)), 1, lower_count-1))
            lower_grasp = carry_anchor
            if args.continuous_seat_ik and (station_plan_active or rebase_all_arrivals):
                # At a settled station, build the lowering targets with the
                # grip observed at arrival. Keep the original carry anchor
                # intact in the trace so slip remains visible.
                lower_grasp = np.linalg.solve(actual_object[i-1], actual_pad[i-1])
                arrival_grasp = {
                    "measurement_source_frame": int(frames[i-1]),
                    "object_to_pad": lower_grasp.tolist(),
                    "translation_from_carry_mm": float(1000. * np.linalg.norm(
                        lower_grasp[:3, 3] - carry_anchor[:3, 3])),
                    "rotation_from_carry_deg": float(np.degrees(Rotation.from_matrix(
                        carry_anchor[:3, :3].T @ lower_grasp[:3, :3]).magnitude())),
                }
                if station_plan_active:
                    station_plan_transitions[-1]["lower_grasp_at_arrival"] = arrival_grasp
                else:
                    if terminal_transfer:
                        terminal_seat_grasp = lower_grasp.copy()
                    other_arrival_grasps.append(dict(arrival_grasp, lowering_control_row=i,
                                                     support_id=str(support_ids[carry_release_row])))
            lower_object_targets, lower_pad_targets, lower_base_targets = anchored_carry_reference(
                actual_object[i-1].copy(), carry_goal_object, lower_grasp, previous_base,
                carry_destination_base, collision_vertices, lower_origin_top,
                _lift_hold_mm,
                lower_travel_rows, lower_count-lower_travel_rows)
            lower_pad = np.repeat(lower_pad_targets[-1][None, :, :], n-i, axis=0)
            lower_pad[:lower_count] = lower_pad_targets
            lower_base = np.repeat(carry_destination_base[None, :], n-i, axis=0)
            lower_base[:lower_count] = lower_base_targets
            lower_scene, lower_robot = _build_scene()
            lower_joint_map = {joint.get_name(): j for j, joint in enumerate(lower_robot.get_active_joints())}
            lower_arm = [lower_joint_map[joints[j].get_name()] for j in arm]
            lower_options = dict(solve_options)
            if station_plan_active:
                lower_options["torso_reference"] = np.repeat(carry_station_torso[None], n-i, axis=0)
                station_plan_transitions[-1]["lowering_control_row"] = i
                station_plan_transitions[-1]["actual_world_se2_at_lowering"] = (measured_base[i] + base_offset).tolist()
            if args.ik_object_gaze == "whole":
                lower_options["object_gaze_targets"] = reference[i:, :3, 3]
            elif args.ik_object_gaze == "release-frustum" and (
                    not protect_before_regrasp or regrasp_contact[:i].any()):
                gaze = np.repeat(lower_object_targets[-1:, :3, 3], n-i, axis=0)
                gaze[:lower_count] = lower_object_targets[:, :3, 3]
                lower_options.update(object_gaze_targets=gaze, gaze_frustum=True)
            lower_options.pop("initial_seed", None)
            lower_options.pop("pin_initial_state", None)
            lower_options["ref_yaw"] = lower_base[:, 2]
            lower_options["initial_state"] = np.r_[
                previous_base[:2]-lower_base[0, :2],
                np.arctan2(np.sin(previous_base[2]-lower_base[0, 2]),
                           np.cos(previous_base[2]-lower_base[0, 2])), previous_arm]
            for key in ("hand_task_scales", "secondary_tgt", "base_hold_profile", "base_range_profile", "head_reference"):
                if lower_options.get(key) is not None:
                    lower_options[key] = lower_options[key][i:]
            if camera_observations is not None and not args.no_head_ik and (
                    not protect_before_regrasp or regrasp_contact[:i].any()):
                camera_clock = frames[i:].astype(float)
                camera_clock[:lower_count] = frames[carry_release_row]
                lower_options["head_reference"] = np.column_stack([
                    np.interp(camera_clock, frames, axis) for axis in head_reference.T])
            lower_inputs = (lower_robot, "right", lower_arm, limits,
                            lower_base[:, 0], lower_base[:, 1],
                            list(zip(lower_pad[:, :3, 3], lower_pad[:, :3, :3])),
                            lower_pad[:, :3, 3], bp.se2_pose, bp._gripper_pad_fk)
            lower_solved_base, lower_solved_arm, lower_pos_error, lower_ori_error = lrt.solve_wbc_track(
                *lower_inputs, **lower_options)
            if args.record_lower_ik and not trial:
                np.savez_compressed(out / f"lower_ik_{i:05d}.npz", lower_start_row=i,
                                    source_frames=frames[i:], source_time_frames=frames[i:].astype(float),
                                    base_world_se2=lower_solved_base + base_offset, q_plan=lower_solved_arm,
                                    joint_names=np.array([joints[k].get_name() for k in arm]),
                                    loaded_pair_sha256=loaded_pair_sha256)
            lower_base_history = np.vstack((previous_base[None, :], lower_solved_base))
            lower_arm_history = np.vstack((previous_arm[None, :], lower_solved_arm))
            lower_base_steps = np.linalg.norm(np.diff(lower_base_history[:, :2], axis=0), axis=1)
            lower_yaw_steps = np.abs(np.arctan2(np.sin(np.diff(lower_base_history[:, 2])),
                                                np.cos(np.diff(lower_base_history[:, 2]))))
            lower_joint_steps = np.max(np.abs(np.diff(lower_arm_history, axis=0)), axis=1)
            if (np.any(lower_base_steps > base_step_max+1e-6)
                    or np.any(lower_yaw_steps > np.deg2rad(yaw_step_max)+1e-6)
                    or np.any(lower_joint_steps > np.deg2rad(joint_step_max)+1e-6)):
                raise ValueError("settled anchored lowering WBC exceeded an adjacent-row command limit")
            pad[i:] = lower_pad
            target_p, target_R = pad[:, :3, 3], pad[:, :3, :3]
            base[i:] = carry_destination_base
            q_plan[i:] = lower_solved_arm
            pos_error[i:] = lower_pos_error
            ori_error[i:] = lower_ori_error
            carry_lower_start_row = i
            carry_lower_settled = True
            carry_plan_replanned_rows[i:] = True
            print(f"Settled hover at {frames[i]}; anchored lower spans "
                  f"{frames[i]} to {frames[i+lower_count-1]} in {lower_count} rows")
        carry_hover_wait_rows[i] = bool(carry_anchor is not None and carry_hover_row >= 0
                                        and i >= carry_hover_row and carry_lower_start_row < 0)
        carry_lower_started_rows[i] = bool(carry_lower_start_row >= 0 and i >= carry_lower_start_row)
        if carry_anchor is not None and not carry_anchor_released:
            live_carry_anchor[i] = carry_anchor
            live_carry_anchor_rows[i] = True
        if args.settled_release and placing and not withdrawal_seen:
            # Retiming advances each original row once, with a lower joint/drive velocity.
            substeps *= 2
            steps[i] = substeps
            release_slow_rows[i] = True
        physics_frame_offsets[i+1] = physics_frame_offsets[i] + substeps
        _plan_step = float(np.linalg.norm(base[i, :2]-previous_base[:2]))
        premature_transport[i] = transport_lock[i] and _plan_step > _premature_mm/1000.
        transport_authorized[i] = not (transport_lock[i] or pending_lift_rows[i])

        same_seat_authorized = bool(i and authorized[i-1] and support
                                    and support == support_ids[i-1] and placing and base_settled[i])
        seat_loaded = same_seat_authorized and support_impulse[support][i-1] >= previous_load
        current_auth = seat_loaded
        align_loaded_seat = False
        if args.settled_release and same_seat_authorized and not withdrawal_seen:
            seat_axis = scene_supported_reference[placement_request[i], :3, 2]
            aligned = actual_object[i-1, :3, 2] @ seat_axis >= seat_alignment_cos
            correction_active = seat_correction_grasp is not None and not release_started
            if correction_active:
                speed = (np.linalg.norm(object_linear_velocity[i-1])
                         + object_radius * np.linalg.norm(object_angular_velocity[i-1]))
                settled = aligned and speed * stability_horizon_s <= rest_span_m
                if not settled:
                    # A fleeting upright impact must not freeze the correcting target.
                    seat_anchor = None
                    seated_stable_steps = 0
            else:
                settled = aligned
            if seat_anchor is None:
                align_loaded_seat = not settled
                if seat_loaded and not align_loaded_seat:
                    # Anchor only when the validated pose also bears load.
                    seat_anchor = actual_pad[i-1].copy()
                    seated_stable_steps = 0
                align_loaded_seat |= not seat_loaded
            current_auth = seat_loaded and (release_started or seated_stable_steps >= _hold_min)
        unloading = seat_anchor is not None and placing and not withdrawal_seen
        loading_dwell = args.stable_support_frames
        # Transfer load before asking a rigid grip to settle upright. The jaw
        # still stays closed until the original release gate authorizes opening.
        support_unload_enabled = (station_plan_active and args.continuous_seat_ik
                                  and station_plan.get("transfer_before_upright") is True)
        support_unload_enabled = support_unload_enabled or terminal_transfer_row
        load_history = slice(i-loading_dwell, i)
        supported_unload = bool(
            support_unload_enabled and placing and right_holding and not withdrawal_seen
            and i >= loading_dwell
            and np.all(support_ids[load_history] == support)
            and np.all(base_settled[load_history])
            and not np.any(support_collision_substeps[load_history])
            and np.all(held_support_impulse[load_history] >= support_fraction*mass*9.81*steps[load_history]/250))
        if same_seat_authorized:
            release_jaw_request[i] = float(max(np.max(grip[i]), np.max(grip[placement_request[i]])))
        if terminal_transfer_row:
            current_auth = bool(current_auth and (release_started or transfer_steps >= transfer_count))
        release_execute_authorized[i] = current_auth
        requested = float(np.max(grip[i]) if current_auth or not plans else plans[0].aperture[i])
        if current_auth:
            # The load can arrive after the authored opening row has passed.
            requested = max(requested, float(np.max(grip[placement_request[i]])))
        secured_preload = False
        if execution_seed is not None:
            if (staged_acquire and i > close_idx and base_settled[i]
                    and bilateral_substeps[i-1] > 0 and not current_auth):
                # Bilateral touch is not yet a load-bearing pinch. Add preload
                # using the last measured contact force and the jaw stiffness.
                deficit = max(0., grasp_force_threshold_n - grasp_normal_force_n[i-1].min())
                floor = max(_min_width, closed_width - .5 * (open_width - closed_width))
                grasp_width_command = max(floor, grasp_width_command - deficit / finger_stiffness)
            if (args.carry_slip_feedback and i >= 2 and carry_permitted_rows[i]
                    and carry_permitted_rows[i-1] and carry_anchor is not None
                    and not carry_anchor_released and not current_auth and not unloading
                    and not placing and not carry_lower_active
                    and bilateral_substeps[i-1] == steps[i-1] and held_support_impulse[i-1] == 0.):
                floor = max(_min_width, closed_width - .5 * (open_width - closed_width))
                next_width = slip_preload_width(
                    commanded_width, floor, rest_span_m, carry_anchor,
                    actual_pad[i-2:i], actual_object[i-2:i])
                secured_preload = next_width < commanded_width and right_holding
                if secured_preload:
                    grasp_width_command = next_width
            requested = open_width if i < close_idx or current_auth else grasp_width_command
            if (candidate is not None and staged_acquire and not current_auth
                    and requested < commanded_width):
                # Take the available open-to-pinch stroke across the same
                # continuous-contact dwell used to qualify the physical hold.
                jaw_step = (open_width - closed_width) / args.stable_support_frames
                requested = max(requested, commanded_width - jaw_step)
        new_grasp_window = bool(
            i and withdrawal_seen and release_open_latched
            and frames[i] > release_open_frame
            and any(w["first"] > release_open_frame
                    and w["first"] <= frames[i] <= w["last"]
                    for w in declared_regrasp_windows)
            and states[i] != states[i-1]
            and float(np.max(grip[i])) < float(np.max(grip[i-1])) - .002
            and object_ids[i] == release_open_object
            and support == release_open_support and support == support_ids[i-1]
            and base_settled[i] and not carry_blocked)
        new_grasp_window |= bool(same_support_regrasp and release_open_latched
                                 and i >= close_row and base_settled[i] and not carry_blocked)
        if args.rest_before_source_rejoin and release_open_latched and not rest_before_rejoin_verified:
            new_grasp_window = False
        if new_grasp_window:
            if deferred_close >= 0:
                deferred_approach = True
                deferred_carry_source = deferred_close
                deferred_open_width = commanded_width
                withdrawal_rebase = None
                regrasp_evidence.append(dict(source_frame=int(frames[deferred_close]),
                                             approach_frame=int(frames[i]), support=support,
                                             rest_seconds=float(steps[rest_check_start:i].sum()/250.)))
            rest_check_start = -1
            rest_before_rejoin_verified = False
            carry_anchor = None
            carry_anchor_released = False
            carry_release_row = carry_hover_row = carry_lower_start_row = -1
            carry_lower_rows = 0
            carry_destination_base = None
            carry_goal_object = None
            seat_anchor = None
            seat_approach_grasp = None
            seat_correction_grasp = None
            seat_correction_xy = None
            seat_previous_corrected = None
            retreat_origin = None
            measured_seat_pad = None
            transfer_steps = 0
            seated_stable_steps = 0
            jaw_command = None
            release_started = False
            release_open_latched = False
            release_open_width = 0.
            post_release_grasp_pending = True
            release_open_reset_rows[i] = True
        post_release_grasp_window_rows[i] = new_grasp_window
        if release_open_latched:
            requested = max(requested, release_open_width)
            if mesh_handoff and withdrawal_seen and args.settled_release:
                # After supported separation, clear the whole object during the
                # retreat. The approach opening was sized for the grasp section.
                requested = min(float(joints[j].get_limits()[0][1]) for j in fingers)
        elif same_support_regrasp and post_release_grasp_pending and base_settled[i]:
            requested = min(requested, released_grasp_width)
        if deferred_approach:
            anchor = actual_object[i-1] @ released_grasp_anchor
            measured = actual_pad[i-1]
            deferred_closing |= (np.linalg.norm(anchor[:3, 3] - measured[:3, 3]) <= base_step_xy
                                 and Rotation.from_matrix(anchor[:3, :3].T @ measured[:3, :3]).magnitude()
                                 <= base_step_yaw)
            requested = released_grasp_width if deferred_closing else deferred_open_width
        if staged_acquire and i >= close_row and base_settled[i]:
            source_close_drive[i] = not deferred_approach or deferred_closing
        requested = max(requested, _min_width)
        opening = requested > commanded_width
        desired_width = right_aperture(requested, commanded_width, base_settled[i],
                                       right_holding, current_auth, secured_preload)
        if current_auth and desired_width > commanded_width:
            if not release_open_latched:
                released_grasp_anchor = np.linalg.solve(actual_object[i-1], actual_pad[i-1])
                released_grasp_width = commanded_width
                release_open_frame = int(frames[i])
                release_open_support = str(support)
                release_open_object = str(object_id)
                if defer_regrasp:
                    deferred_close = next((
                        close for _, close, _ in _source_spans
                        if close > i and support_ids[close] == support and object_ids[close] == object_id
                        and any(w.get("same_support") and w["first"] > release_open_frame
                                and w["first"] <= frames[close] <= w["last"]
                                for w in declared_regrasp_windows)), -1)
            release_open_latched = True
            release_open_width = max(release_open_width, desired_width)
        release_open_latched_rows[i] = release_open_latched
        if i and (support != seat_hold_support or desired_width < commanded_width):
            seat_hold_support = None
        if (placing and base_settled[i] and i and not current_auth
                and support and support == support_ids[i-1]):
            loaded = held_support_impulse[i-1] >= support_fraction*mass*9.81*steps[i-1]/250
            if loaded:
                k = placement_request[i]
                released_pose = (scene_supported_reference[k] if k >= 0
                                 else scene_supported_reference[i])
                angular = released_pose[:3,2] @ actual_object[i-1,:3,2]
                nearby = np.linalg.norm(released_pose[:2,3]-actual_object[i-1,:2,3]) <= .04
                samples = slice(max(0,i-3), i)
                stable = i >= 3 and np.all(support_ids[samples] == support) and np.all(
                    held_support_impulse[samples] >= support_fraction*mass*9.81*steps[samples]/250)
                supported_seat = (stable and k >= 0 and support == support_ids[k]
                                  and nearby and angular >= seat_alignment_cos)
                would_leave = opening and (np.linalg.norm(pad[i,:3,3]-pad[i-1,:3,3]) > .004
                                          or np.linalg.norm(pad[i,:3,:3]-pad[i-1,:3,:3]) > .04)
                if supported_seat or would_leave:
                    seat_hold_support = support
        if deferred_close >= 0 and release_open_latched and i and measured_opening[i-1]:
            seat_hold_support = None
        seat_wait[i] = seat_hold_support is not None and not unloading
        if seat_wait[i]:
            issued_pad[i] = issued_pad[i-1]
        base_target = previous_base if (seat_wait[i] or transport_lock[i]) else goal
        scale = slow_factor_rows[i] if _slow_on else 1.
        bound = np.r_[base_step_xy, base_step_xy, base_step_yaw]*scale
        if fixed_station is not None:
            base_target = fixed_station
        base_delta = np.clip(base_target-previous_base, -bound, bound)
        issued_base[i] = previous_base + base_delta
        target_position = target_p[i]
        target_rotation = target_R[i]
        if staged_acquire and i >= close_row and i:
            if acquisition_grasp is None:
                object_pose = actual_object[i-1]
                grasp_targets = source_pad if execution_seed is not None else pad
                acquisition_grasp = (candidate_anchor.copy() if candidate is not None or mesh_handoff
                                     else np.linalg.solve(reference[close_row], grasp_targets[close_row]))
                if station_pickup_grasp is not None and not ever_lifted:
                    if object_ids[close_row] != station_plan["pickup_grasp"]["object_id"]:
                        raise ValueError("Release station pickup grasp uses a different object")
                    acquisition_grasp = station_pickup_grasp.copy()
                if same_support_regrasp:
                    acquisition_grasp = released_grasp_anchor.copy()
                grasp_world = object_pose @ acquisition_grasp
                pickup_shift = tool_support_lift(robot, actual_pad[i-1], grasp_world,
                                                  supports.get(origin))
                pickup_up = object_pose[2, :3]
                drop = next((k for k in sorted(requested_open)
                             if k > close_row and support_ids[k] in supports), None)
                drop_shift = 0.
                if drop is not None:
                    drop_pose = scene_supported_reference[drop]
                    projected_up = float(drop_pose[2, :3] @ pickup_up)
                    if projected_up > 0.5:
                        drop_shift = tool_support_lift(
                            robot, actual_pad[i-1], drop_pose @ acquisition_grasp,
                            supports[support_ids[drop]]) / projected_up
                needed = max(pickup_shift, drop_shift)
                if collision_vertices is not None:
                    top = object_pose[2,3] + (collision_vertices @ object_pose[2, :3]).max()
                    available = max(0., top - grasp_world[2,3])
                    needed = min(needed, available)
                acquisition_grasp[:3, 3] += pickup_up * needed
                grasp_clearance_m[i] = needed
            target_grasp = actual_object[i-1] @ acquisition_grasp
            target_position, target_rotation = target_grasp[:3, 3], target_grasp[:3, :3]
            grasp_loaded = (execution_seed is None
                            or (i and grasp_normal_force_n[i-1].min() >= grasp_force_threshold_n))
            qualified_width = closed_width if candidate is not None else grip[close_row].max()
            if (base_settled[i] and prev_contact and grasp_loaded
                    and clearance_known and _lift_clearance_mm
                    and desired_width <= qualified_width + 1e-12):
                if initial_lift_pad is None:
                    initial_lift_pad = actual_pad[i-1].copy()
                initial_lift_progress = min((_lift_clearance_mm + _lift_clearance_mm-_lift_hold_mm)/1000.,
                                            initial_lift_progress + base_step_xy*.5)
                target_position = initial_lift_pad[:3, 3] + [0., 0., initial_lift_progress]
                target_rotation = initial_lift_pad[:3, :3]
                initial_lift_rows[i] = True
        if same_support_placement and placing and i >= carry_release_row and not current_auth:
            seat_pose = scene_supported_reference[carry_release_row]
            if same_support_seat is None and np.linalg.norm(
                    seat_pose[:2, 3] - actual_object[i-1, :2, 3]) <= .04:
                # Preserve the measured grasp until the supported placement is reached.
                same_support_seat = seat_pose @ np.linalg.solve(actual_object[i-1], actual_pad[i-1])
            if same_support_seat is not None:
                target_position = same_support_seat[:3, 3]
                target_rotation = same_support_seat[:3, :3]
        preclear_retreat = bool(
            args.settled_release and i and placing and not withdrawal_seen
            and release_open_latched and measured_opening[i-1] and not bilateral_substeps[i-1]
            and support == support_ids[i-1] and support_impulse[support][i-1] >= previous_load)
        if preclear_retreat and retreat_origin is None:
            retreat_origin = actual_pad[i-1].copy()
        retreating = (args.settled_release and release_open_latched and retreat_origin is not None
                      and (withdrawal_seen or preclear_retreat) and not same_support_regrasp)
        if args.settled_release and same_support_placement and placing and not unloading:
            measured = actual_object[i-1]
            if seat_approach_grasp is None:
                seat_approach_grasp = np.linalg.solve(measured, actual_pad[i-1])
            # Establish the frozen seat orientation above the support. Rate-limit
            # the hull's descent so it does not strike the seat while rotating.
            object_target = scene_supported_reference[i].copy()
            measured_bottom = measured[2, 3] + (release_vertices @ measured[2, :3]).min()
            desired_bottom = object_target[2, 3] + (release_vertices @ object_target[2, :3]).min()
            allowed_bottom = measured_bottom - 2.*rest_span_m*substeps/transfer_count
            object_target[2, 3] += max(desired_bottom, allowed_bottom) - desired_bottom
            goal_pad = object_target @ seat_approach_grasp
            target_position, target_rotation = goal_pad[:3, 3], goal_pad[:3, :3]
        if (args.auto_grasp and args.settled_release and placing and i
                and not unloading and not withdrawal_seen and i >= carry_release_row >= 0
                and carry_lower_start_row >= 0 and i >= carry_lower_start_row + carry_lower_rows
                and bilateral_substeps[i-1] >= np.ceil(.6*steps[i-1])
                and support in supports and "collision_mesh" not in supports[support]):
            support_spec = supports[support]
            center = np.asarray(support_spec["center"])
            measured = actual_object[i-1]
            vertices = release_vertices @ measured[:3,:3].T + measured[:3,3]
            axes = Rotation.from_euler("z", float(support_spec.get("yaw", 0.))).as_matrix()[:2,:2]
            inside = np.all(np.abs((vertices[:,:2]-center[:2]) @ axes)
                            <= support_spec["half_extents"])
            held_load = held_support_impulse[i-1] >= previous_load
            if inside and not support_collision_substeps[i-1]:
                if not held_load:
                    gap = max(0., float(vertices[:,2].min()-center[2]))
                    # Use the same seating rate as the existing measured descent.
                    step = min(gap + .0006, 2.*rest_span_m*substeps/transfer_count)
                    measured_seat_pad = actual_pad[i-1].copy()
                    measured_seat_pad[2,3] -= step
                if measured_seat_pad is not None:
                    target_position = measured_seat_pad[:3,3]
                    target_rotation = measured_seat_pad[:3,:3]
                    measured_seat_rows[i] = True
        if (i in requested_open and support in supports and right_holding
                and not withdrawal_seen and not authorized[i-1]):
            seat_press_armed = True
        if i and authorized[i-1]:
            seat_press_armed = False
        if (args.settled_release and not args.auto_grasp and seat_press_armed
                and placing and right_holding
                and not withdrawal_seen and i >= carry_release_row >= 0
                and not authorized[i-1] and support in supports
                and not support_collision_substeps[i-1] and not seat_wait[i]):
            # round1 release seam: the anchored lower's quintic tail stops pressing at
            # its target, so the carried object can hang a few mm off the destination
            # support with zero load exactly while the authored open window runs
            # (chairbottle hung ~4 mm off the wooden chair seat with zero load through
            # F156-168 and its authored open intent is a single row). Armed at the
            # authored open row, the press keeps seating from the measured pad at the
            # auto-grasp path's bounded rate until the SAME release threshold verifies
            # or the gate authorizes. When seat_wait already owns the seated phase
            # (its own bounded descent + hold) this press stays out — holding the
            # contact-drifted measured pose ground the fingers into the support
            # (456 round1-fix4/5 finger/chair collisions). Gate values and the
            # release gate are untouched.
            support_spec = supports[support]
            measured = actual_object[i-1]
            vertices = release_vertices @ measured[:3,:3].T + measured[:3,3]
            top, inside = _support_seat_surface(vertices, support_spec)
            held_load = held_support_impulse[i-1] >= previous_load
            if not inside and prev_contact and not held_load:
                # Recover the authored footprint before descending. Keep the
                # object-relative grasp and stay above the destination surface.
                reference_pose = scene_supported_reference[placement_request[i]]
                goal_object = measured.copy()
                offset = reference_pose[:2, 3] - measured[:2, 3]
                distance = np.linalg.norm(offset)
                if distance > 0.:
                    goal_object[:2, 3] += offset * min(1., base_step_xy / distance)
                goal_object[2, 3] = max(measured[2, 3], reference_pose[2, 3])
                measured_seat_pad = goal_object @ np.linalg.solve(measured, actual_pad[i-1])
                target_position = measured_seat_pad[:3,3]
                target_rotation = measured_seat_pad[:3,:3]
                measured_seat_rows[i] = True
            if inside:
                if not held_load:
                    gap = max(0., float(vertices[:,2].min()-top))
                    # Use the same seating rate as the existing measured descent.
                    step = min(gap + .0006, 2.*rest_span_m*substeps/transfer_count)
                    measured_seat_pad = actual_pad[i-1].copy()
                    measured_seat_pad[2,3] -= step
                if measured_seat_pad is not None:
                    # Hold the pressed pose on loaded rows too: reverting to the plan
                    # target unseats the object every other row (round1-fix2
                    # oscillation -201.8/-199.9 mm, load never 3 stable frames).
                    target_position = measured_seat_pad[:3,3]
                    target_rotation = measured_seat_pad[:3,:3]
                    measured_seat_rows[i] = True
        force_seat_solve = False
        if (terminal and placing and prev_contact and not unloading and not retreating
                and not support_collision_substeps[i-1]):
            measured = actual_object[i-1]
            goal_object = measured.copy()
            goal_pose = scene_supported_reference[terminal_request]
            footprint = release_vertices @ measured[:3, :3].T + measured[:3, 3]
            top, inside = _support_seat_surface(footprint, supports[support])
            loaded = held_support_impulse[i-1] >= previous_load
            if not inside:
                offset = goal_pose[:2, 3] - measured[:2, 3]
                goal_object[:2, 3] += offset * min(1., base_step_xy / max(np.linalg.norm(offset), 1e-12))
                goal_bottom = goal_pose[2, 3] + (release_vertices @ goal_pose[2, :3]).min()
                recover_height = max(0., goal_bottom + rest_span_m - footprint[:, 2].min())
                goal_object[2, 3] += min(recover_height, 2. * rest_span_m * substeps / transfer_count)
            else:
                bottom = footprint[:, 2].min()
                goal_object[:3, :3] = goal_pose[:3, :3]
                if not loaded:
                    bottom -= min(max(0., bottom - top) + .0006,
                                  2. * rest_span_m * substeps / transfer_count)
                goal_object[2, 3] = bottom - (release_vertices @ goal_object[2, :3]).min()
            if not inside or not loaded or measured_seat_pad is None:
                measured_seat_pad = goal_object @ np.linalg.solve(measured, actual_pad[i-1])
            if terminal_load_feedback:
                if terminal_seat_grasp is None:
                    terminal_seat_grasp = (seat_approach_grasp.copy() if seat_approach_grasp is not None
                                           else np.linalg.solve(measured, actual_pad[i-1]))
                if inside:
                    if terminal_transfer_row:
                        if terminal_seat_xy is None:
                            terminal_seat_xy = measured[:2,3].copy()
                        goal_object[:2,3] = terminal_seat_xy
                    goal_object[2, 3] = top - (release_vertices @ goal_object[2, :3]).min()
                    seat_pad = goal_object @ terminal_seat_grasp
                    if terminal_seat_z is None:
                        terminal_seat_z = max(seat_pad[2, 3], measured_seat_pad[2, 3])
                    weight_impulse = mass * 9.81 * steps[i-1] / 250.
                    error = np.clip(1. - held_support_impulse[i-1] / weight_impulse, -1., 1.)
                    step = 2. * rest_span_m * substeps / (transfer_count * args.stable_support_frames)
                    terminal_seat_z = np.clip(terminal_seat_z - step * error,
                                              seat_pad[2, 3] - rest_span_m, seat_pad[2, 3] + rest_span_m)
                    seat_pad[2, 3] = terminal_seat_z
                    measured_seat_pad = seat_pad
                    terminal_load_rows.append(i)
                    force_seat_solve = True
                else:
                    terminal_seat_z = None
            target_position = measured_seat_pad[:3, 3]
            target_rotation = measured_seat_pad[:3, :3]
            measured_seat_rows[i] = True
            align_loaded_seat = False
        if align_loaded_seat:
            measured = actual_object[i-1]
            corrected = scene_supported_reference[placement_request[i]].copy()
            if seat_correction_grasp is None:
                # Re-estimating the grasp each row feeds slip and recoil into the seating target.
                seat_correction_grasp = np.linalg.solve(measured, actual_pad[i-1])
                seat_correction_xy = measured[:2, 3].copy()
            corrected[:2, 3] = seat_correction_xy
            vertices = release_vertices @ corrected[:3, :3].T + corrected[:3, 3]
            top, inside = _support_seat_surface(vertices, supports[support])
            if not inside:
                offset = scene_supported_reference[placement_request[i], :2, 3] - seat_correction_xy
                seat_correction_xy += offset * min(1., base_step_xy / max(np.linalg.norm(offset), 1e-12))
                corrected[:2, 3] = seat_correction_xy
                vertices = release_vertices @ corrected[:3, :3].T + corrected[:3, 3]
                top, inside = _support_seat_surface(vertices, supports[support])
            bottom = (release_vertices @ measured[2, :3]).min() + measured[2, 3]
            if inside:
                descent = 2. * rest_span_m * substeps / transfer_count
                bottom = max(top, bottom - descent)
            corrected[2, 3] = bottom - (release_vertices @ corrected[2, :3]).min()
            goal_pad = corrected @ seat_correction_grasp
            if seat_previous_corrected is not None:
                # Compensate the prior seating pose's residual within the existing
                # task-space step budget. Keep the corrected support goal as the reference.
                residual = seat_previous_corrected[:3, :3] @ measured[:3, :3].T
                compensated = goal_pad.copy()
                compensated[:3, :3] = residual @ goal_pad[:3, :3]
                compensated[:3, 3] += seat_previous_corrected[:3, 3] - measured[:3, 3]
                if inside and not seat_loaded and prev_contact and not support_collision_substeps[i-1]:
                    # Recover the measured vertical tracking shortfall while the
                    # object is still pinched. The support test uses force readback.
                    lag_z = actual_pad[i-1, 2, 3] - right_task_pad[i-1, 2, 3]
                    compensated[2, 3] = min(compensated[2, 3], goal_pad[2, 3] - max(0., lag_z))
                goal_pad = bounded_pad_step(
                    goal_pad, compensated, base_step_xy, base_step_yaw)
            seat_previous_corrected = corrected
            target_position, target_rotation = goal_pad[:3, 3], goal_pad[:3, :3]
        else:
            seat_previous_corrected = None
        guard_release = bool(i and args.rest_before_source_rejoin and release_open_latched)
        if guard_release:
            if retreat_origin is None:
                retreat_origin = actual_pad[i-1].copy()
            retreating = True
            issued_base[i] = previous_base
        if retreating:
            current_pad = actual_pad[i-1]
            object_center = actual_object[i-1, :3, 3]
            object_motion = (np.linalg.norm(object_dynamic.get_linear_velocity())
                             + object_radius*np.linalg.norm(object_dynamic.get_angular_velocity())) * substeps/250.
            required_gap = 2.*rg.PAD_FWD
            current_gap = np.linalg.norm(current_pad[:3, 3]-object_center) - object_radius - object_motion
            target_gap = required_gap
            if guard_release and not withdrawal_seen and current_gap < required_gap:
                # Command past the clearance boundary by one physical tick.
                # Measured tracking otherwise can approach it without crossing.
                target_gap += base_step_xy / substeps
            step_m = max(0., min(base_step_xy, target_gap-current_gap))
            if guard_release and not (measured_opening[i-1] or withdrawal_seen):
                step_m = 0.
            direction = (withdrawal_direction(robot, object_dynamic, current_pad, step_m,
                                              substeps/250, supports.get(support),
                                              float(meta.get("support_height_m", .045)))
                         if step_m else np.zeros(3))
            target_position = current_pad[:3, 3] + step_m*direction
            target_rotation = retreat_origin[:3, :3]
            source_retreat = source_pad[i]
            source_gap = (np.linalg.norm(source_retreat[:3, 3]-object_center)
                          - object_radius - object_motion)
            if (not guard_release and source_gap >= required_gap
                    and tool_support_lift(robot, current_pad, source_retreat, supports.get(support)) <= 1e-6):
                target_position = source_retreat[:3, 3]
                target_rotation = source_retreat[:3, :3]
            elif guard_release:
                guarded_rest_rows[i] = not rest_before_rejoin_verified
                if rest_before_rejoin_verified:
                    if terminal and release_source_start >= 0:
                        keepout = object_radius + object_motion + required_gap
                        if release_source_cursor < 0:
                            # The authored release itself can still be inside
                            # the keep-out. Begin at its first clear retreat pose.
                            source_xyz = source_pad[release_source_start:original_count, :3, 3]
                            release_center = scene_supported_reference[release_source_start, :3, 3]
                            reference_gap = np.linalg.norm(source_xyz - release_center, axis=1)
                            measured_gap = np.linalg.norm(source_xyz - object_center, axis=1)
                            # Select the authored entry with a step of nominal
                            # margin. The live object still gates every move.
                            clear_source = np.flatnonzero(
                                (reference_gap >= object_radius + required_gap + base_step_xy)
                                & (measured_gap >= keepout))
                            if len(clear_source):
                                release_source_cursor = release_source_start + int(clear_source[0])
                        elif release_source_reached[i-1]:
                            release_source_cursor = min(release_source_cursor + 1, original_count - 1)
                        if release_source_cursor >= 0:
                            source_retreat = source_pad[release_source_cursor].copy()
                            # Preserve source XY and rotation. Raise the source
                            # target only by the tool's collision-envelope deficit.
                            release_source_support_lift_m[i] = max(
                                tool_support_lift(robot, current_pad, source_retreat, table)
                                for table in supports.values())
                            source_retreat[2, 3] += release_source_support_lift_m[i]
                            release_source_rows[i] = release_source_cursor
                    if getattr(args, "continuous_release_rejoin", False):
                        rejoin_pad = bounded_release_rejoin(
                            current_pad, right_task_pad[i-1], source_retreat, object_center,
                            object_radius + object_motion + required_gap, base_step_xy, base_step_yaw)
                        target_position = right_task_pad[i-1, :3, 3]
                        target_rotation = right_task_pad[i-1, :3, :3]
                        clear = rejoin_pad is not None
                    else:
                        rejoin_pad = bounded_pad_step(current_pad, source_retreat, base_step_xy, base_step_yaw)
                        delta = rejoin_pad[:3, 3] - current_pad[:3, 3]
                        along = np.clip((object_center-current_pad[:3, 3]) @ delta / max(delta @ delta, 1e-12), 0., 1.)
                        closest = current_pad[:3, 3] + along*delta
                        clear = np.linalg.norm(closest-object_center) - object_radius - object_motion >= required_gap
                    if clear:
                        middle = bounded_pad_step(current_pad, rejoin_pad, base_step_xy / 2., base_step_yaw / 2.)
                        lift = max(tool_support_lift(robot, current_pad, sample, table)
                                   for table in supports.values() for sample in (middle, rejoin_pad))
                        if lift > 1e-6 and release_source_rows[i] >= 0:
                            # An intermediate pose may catch a table edge even
                            # with a clear goal. Raise in place before crossing.
                            above = right_task_pad[i-1].copy()
                            above[2, 3] += min(lift, base_step_xy)
                            rejoin_pad = bounded_release_rejoin(
                                current_pad, right_task_pad[i-1], above, object_center,
                                object_radius + object_motion + required_gap, base_step_xy, base_step_yaw)
                            if rejoin_pad is not None:
                                middle = bounded_pad_step(current_pad, rejoin_pad, base_step_xy / 2., base_step_yaw / 2.)
                                lift = max(tool_support_lift(robot, current_pad, sample, table)
                                           for table in supports.values() for sample in (middle, rejoin_pad))
                        if rejoin_pad is not None and lift <= 1e-6:
                            target_position, target_rotation = rejoin_pad[:3, 3], rejoin_pad[:3, :3]
                            guarded_rejoin_rows[i] = True
                elif not (measured_opening[i-1] or withdrawal_seen):
                    target_position, target_rotation = retreat_origin[:3, 3], retreat_origin[:3, :3]
                elif withdrawal_seen and current_gap >= required_gap:
                    target_position, target_rotation = right_task_pad[i-1, :3, 3], retreat_origin[:3, :3]
                if getattr(args, "continuous_release_rejoin", False) and not rest_before_rejoin_verified:
                    desired = retreat_origin.copy()
                    desired[:3, 3], desired[:3, :3] = target_position, target_rotation
                    # Two interpolation steps for each former full retreat step.
                    limited = bounded_pad_step(right_task_pad[i-1], desired, base_step_xy / 2., base_step_yaw)
                    target_position, target_rotation = limited[:3, 3], limited[:3, :3]
        elif unloading:
            target_position = seat_anchor[:3, 3]
            target_rotation = seat_anchor[:3, :3]
        arm_only_withdrawal = bool(i and retreating and args.keep_torso_on_withdrawal)
        if arm_only_withdrawal:
            desired = right_task_pad[i-1].copy()
            desired[:3, 3], desired[:3, :3] = target_position, target_rotation
            limited = bounded_pad_step(right_task_pad[i-1], desired, base_step_xy, base_step_yaw)
            target_position, target_rotation = limited[:3, 3], limited[:3, :3]
        if unloading or retreating or align_loaded_seat:
            base_delta[:] = 0.
            issued_base[i] = previous_base
        if (not terminal and not retreating and args.evidence_withdrawal_rejoin
                and withdrawal_rebase is not None and i >= withdrawal_rejoin_start):
            if any(w["first"] == int(frames[i]) for w in declared_regrasp_windows):
                withdrawal_rebase = None
            else:
                withdrawal_target = withdrawal_rebase @ source_pad[i]
                target_position = withdrawal_target[:3, 3]
                target_rotation = withdrawal_target[:3, :3]
                base_target = previous_base
                withdrawal_rejoin_rows[i] = True
        # While the object is actually held, keep its collider above the
        # carry floor. If motion was blocked by clearance, lift in place
        # from the measured grasp before the base can resume.
        measured_rearm = bool(args.acquire_clearance and blocked_carry and carry_anchor is not None
                              and clearance_known and prev_contact and lifted_this_grasp)
        physical_rearm_used |= measured_rearm
        if (prev_contact and lifted_this_grasp and clearance_known and _lift_hold_mm
                and not (carry_lower_started_rows[i] or (placing and base_settled[i])
                         or carry_lower_settled)):
            pose = actual_pad[i-1] if blocked_carry else pad[i]
            hand_to_object = (np.linalg.inv(carry_anchor) if carry_anchor is not None and not measured_rearm
                              else np.linalg.solve(actual_pad[i-1], actual_object[i-1]))
            predicted = pose @ hand_to_object
            bottom = float(np.min(collision_vertices @ predicted[2, :3])) + predicted[2, 3]
            if physical_rearm_used and not blocked_carry and carry_anchor is not None:
                planned_now = actual_pad[i-1] @ np.linalg.inv(carry_anchor)
                planned_now_bottom = planned_now[2,3] + (collision_vertices @ planned_now[2,:3]).min()
                bottom += min(0., clearance/1000. + origin_height - planned_now_bottom)
            min_clearance = _lift_clearance_mm if blocked_carry or physical_rearm_used else _lift_hold_mm
            predicted_clearance = (local_clearance(predicted) if local_clearance is not None
                                   else (bottom-origin_height)*1000.)
            if predicted_clearance < min_clearance:
                # Use the existing hysteresis band as recovery headroom.
                rearm_clearance = max(_lift_clearance_mm, _lift_hold_mm)
                rearm_clearance += max(0., _lift_clearance_mm-_lift_hold_mm)
                shift = (rearm_clearance - predicted_clearance) / 1000.
                if carry_anchor is None or measured_rearm:
                    target_position = pose[:3, 3] + [0., 0., shift]
                    target_rotation = pose[:3, :3]
                else:
                    predicted[:3, 3] += [0., 0., shift]
                    corrected_pad = predicted @ carry_anchor
                    target_position = corrected_pad[:3, 3]
                    target_rotation = corrected_pad[:3, :3]
                carry_lift_correction_mm[i] = shift*1000.
            if (args.auto_grasp and carrying and i > args.stable_support_frames
                    and not carry_lift_correction_mm[i]):
                recent = _obj_clearance_mm[i-args.stable_support_frames:i]
                reserve = .5*(_lift_clearance_mm-_lift_hold_mm)
                if np.all(np.isfinite(recent)) and np.all(recent <= _lift_hold_mm+reserve):
                    trend = np.diff(recent)
                    if len(trend) and np.all(trend < 0.):
                        deficit = _lift_hold_mm - (clearance + trend.min())
                        if deficit > 0.:
                            # Correct only a sustained near-floor drop. Keep
                            # source XY and timing continuous through this row.
                            correction = reserve
                            target_position = target_position + [0., 0., correction/1000.]
                            carry_lift_correction_mm[i] = correction
                            carry_clearance_guard[i] = True
        # Keep the task-space request separate from the FK of the rate-limited command.
        right_task_pad[i, :3, :3] = target_rotation
        right_task_pad[i, :3, 3] = target_position
        right_task_pad[i, 3, 3] = 1.
        if args.measured_lock_rejoin and len(arm) == 10 and i:
            if transport_lock[i]:
                rejoin_active = False
            elif transport_lock[i-1]:
                rejoin_active = True
                branch_target = None
                branch_target_row = None
        # round5 共享执行进度: 底盘钉住时腕部不再取 q_plan[i] (它按会移动的计划底盘
        # 解出, 钉住后腕部世界目标失控 —— r6 456 F71-242 命令对实测 P95 ~1009 mm),
        # 而是以上一帧实际解为种子, 在钉住的站位上把臂重解到当前 pad 目标: 固定站位
        # 完成接近/闭爪/抬升 (复核: "等待时应给仍可执行的固定站位抓取/抬升目标")。
        # 每帧步进受 joint_step_max 限制, 解出且躯干包络内、不比上一帧更差才采纳。
        loaded_seat = (args.continuous_seat_ik and placing and carry_lower_settled
                       and right_holding and not current_auth and not retreating)
        continuous_seat = len(arm) == 10 and ((same_support_placement and placement_candidate) or loaded_seat)
        acquire_solve = bool(i and staged_acquire)
        recovery_solve = bool(measured_rearm and carry_lift_correction_mm[i])
        measured_seed = (rejoin_active or continuous_seat or unloading or retreating or acquire_solve
                         or recovery_solve or measured_seat_rows[i] or align_loaded_seat)
        if ((seat_wait[i] and not force_seat_solve) or (base_delayed[i] and not acquire_solve and not unloading and not retreating and not continuous_seat and not carry_lift_correction_mm[i]) or
                (blocked_carry and lifted_this_grasp and not placing and not continuous_seat and not retreating
                 and not carry_lift_correction_mm[i]) or
                (carry_lower_started_rows[i] and not carry_lower_settled)):
            arm_target = previous_arm
        elif ((transport_lock[i] and not carry_lower_started_rows[i])
              or carry_lift_correction_mm[i] or withdrawal_rejoin_rows[i] or measured_seed):
            if seat_kinematics is None:
                seat_kinematics = _build_scene()
                scratch_keys = {joint.get_name(): j for j, joint in enumerate(seat_kinematics[1].get_active_joints())}
                scratch_arm_idx = [scratch_keys[joints[j].get_name()] for j in arm]
            scratch = seat_kinematics[1]
            scratch_q = scratch.get_qpos()
            _seed = q_actual[i-1, arm].copy() if measured_seed else previous_arm.copy()
            if arm_only_withdrawal:
                _seed[6:10] = previous_arm[6:10]
            scratch_q[scratch_arm_idx] = _seed
            scratch.set_root_pose(bp.se2_pose(*issued_base[i]))
            scratch.set_qpos(scratch_q)
            count = 10  # 右臂 6 关节 + 躯干 4 关节 (limits[:10] 与 arm[:10] 对齐)
            bound_center = previous_arm[:count]
            joint_radius = np.deg2rad(joint_step_max) * (scale if measured_seed else 1.)
            lo = np.maximum(limits[:count, 0], bound_center - joint_radius)
            hi = np.minimum(limits[:count, 1], bound_center + joint_radius)
            # 实际关节可微超限位 (PD 过冲) —— 种子在限位外时步长窗可能反转, 收敛到限位内。
            _bad = lo > hi
            if _bad.any():
                _mid = np.clip(_seed[:count][_bad], limits[:count, 0][_bad], limits[:count, 1][_bad])
                lo[_bad] = _mid - 5e-4
                hi[_bad] = _mid + 5e-4
            pink_row = bool(args.pink_acquire_ik and i and acquiring and base_settled[i])
            if pink_row:
                if pink_worker is None:
                    from pink_acquire import PinkIKWorker
                    pink_worker = PinkIKWorker(bp.R1_URDF, rg.PAD_FWD, out/"pink_worker.log")
                solved = pink_worker.solve(frame=int(frames[i]), base=measured_base[i] + base_offset,
                                           seed=_seed[:count], position=target_position,
                                           rotation=target_rotation, dt=1.0/playback_fps,
                                           step_max_deg=joint_step_max, warm=bool(pink_calls[i-1]))
                pink_calls[i] = True
                branch_target = None
                branch_target_row = None
            elif arm_only_withdrawal:
                # Keep a substep of actuator tracking margin inside the same URDF stops.
                wrist_lo, wrist_hi, _ = passive_release_bounds(
                    limits[:6], previous_arm[:6], _seed[:6], joint_radius, substeps)
                wrist_seed = np.clip(_seed[:6], wrist_lo, wrist_hi)
                solved = previous_arm[:count].copy()
                solved[:6] = bp.limit_aware_resolve(
                    scratch, "right", scratch_arm_idx[:6], wrist_seed, wrist_lo, wrist_hi,
                    w_pos=42., w_ori=w_ori, target=(target_position, target_rotation),
                    posture_reference=previous_arm[:6], posture_weight=solve_options["w_cont"])
            else:
                local_posture = unloading or retreating or recovery_solve or loaded_seat or align_loaded_seat
                release_posture = previous_arm[:count] if local_posture else q_plan[i, :count]
                # Keep the verified seating solve until the jaws actually open.
                fit_posture = station_plan is not None and station_plan.get("fixed_station_posture") and (
                    (station_plan_active and guard_release) or (
                        station_plan.get("posture_only") and support == station_plan["support_id"]
                        and retreating and station_ready(
                            history, previous_base, station_goal_world - base_offset, base_step_xy, base_step_yaw)))
                if (fit_posture and i and (measured_opening[i-1] or withdrawal_seen)
                        and not rest_before_rejoin_verified):
                    release_posture = previous_arm[:count].copy()
                    release_posture[6:10] = station_torso
                solved = bp.limit_aware_resolve(scratch, "right", scratch_arm_idx[:count],
                                                _seed[:count], lo, hi,
                                                w_pos=42., w_ori=w_ori,
                                                target=(target_position, target_rotation),
                                                posture_reference=release_posture if measured_seed else None,
                                                posture_weight=(0. if rehomed_station_rows[i] else solve_options["w_cont"] if measured_seed else 0.),
                                                **posture_cost)
            new_p, new_r = bp._gripper_pad_fk(scratch, "right", scratch_arm_idx[:count], solved)
            old_p, _old_r = bp._gripper_pad_fk(scratch, "right", scratch_arm_idx[:count], _seed[:count])
            # round5 分支 transplant: 暖启动臂可能陷在够不到抓取位的 IK 分支 (±10°/帧
            # 窗内无论权重都无法改善 —— 456 实测 100mm 卡死)。用几何种子解一次全新
            # 分支作"分支目标", 臂按每帧 ≤joint_step_max 直线走过去 (走位期允许 pad
            # 误差暂时变大), 到达后回到常规有界微跟踪。
            _fresh_needed = (branch_target is None
                             or branch_target_row is None
                             or np.linalg.norm(target_position - target_p[branch_target_row]) > .005)
            _seed_err = float(np.linalg.norm(old_p - target_position))
            if measured_seed:
                # The solved branch is carried forward through the free span.
                # Reverting to the pre-lock plan can change the arm's branch.
                arm_target = q_plan[i].copy()
                arm_target[:count] = solved
                measured_rejoin_rows[i] = rejoin_active
            elif _fresh_needed and _seed_err > .02 and not pink_row:
                # Transplant seed applies to the solved block only (count=10,
                # right arm + torso). In dual-arm pairs scratch_arm_idx covers
                # both arms, so index the solved block explicitly and leave the
                # opposite arm at its warm-start pose.
                _gseed = _geometry_seed[:count]
                _fq = robot.get_qpos()
                _fq[scratch_arm_idx[:count]] = _gseed
                scratch_q[scratch_arm_idx[:count]] = _gseed
                scratch.set_qpos(scratch_q)
                _flo = limits[:count, 0].copy()
                _fhi = limits[:count, 1].copy()
                _fsolved = bp.limit_aware_resolve(scratch, "right", scratch_arm_idx[:count],
                                                  _gseed, _flo, _fhi,
                                                  w_pos=42., w_ori=2., target=(target_position, target_rotation),
                                                  **posture_cost)
                _fp, _fR = bp._gripper_pad_fk(scratch, "right", scratch_arm_idx[:count], _fsolved)
                if float(np.linalg.norm(_fp - target_position)) < _seed_err - .005:
                    branch_target = previous_arm.copy()
                    branch_target[:count] = _fsolved
                    branch_target_row = i
                    branch_transplants += 1
            if not measured_seed and branch_target is not None:
                _d = branch_target[:count] - previous_arm[:count]
                if float(np.max(np.abs(_d))) <= np.deg2rad(joint_step_max):
                    branch_target = None  # 已走到分支目标, 回到常规微跟踪
                    branch_target_row = None
                else:
                    _step = np.deg2rad(joint_step_max)
                    arm_target = previous_arm.copy()
                    arm_target[:count] = previous_arm[:count] + np.clip(_d, -_step, _step)
                    branch_walk_rows += 1
            if not measured_seed and branch_target is None:
                # round8_station_fix (part 5): fixed-stance re-solve keeps per-frame
                # joint continuity UNCONDITIONALLY by moving toward the freshly solved
                # pose by at most joint_step_max per frame (same rule as the round5
                # branch-transplant walk).  Part 4's all-or-nothing guard froze the arm
                # (every re-solve rejected -> pad never arrived -> bilateral 0); this
                # always-advancing walk reaches the pad while every arm step stays
                # <= joint_step_max.  Accept the full solve only when it is within one
                # step; otherwise step toward it.  No gate value is changed.
                _sl = np.clip(solved[:count]-previous_arm[:count],
                              -np.deg2rad(joint_step_max), np.deg2rad(joint_step_max))
                _step_arm = previous_arm[:count] + _sl
                if np.allclose(_step_arm, solved[:count], atol=1e-9):
                    # reached the solve within one step -> adopt it fully
                    if np.linalg.norm(new_p-target_position) <= np.linalg.norm(old_p-target_position):
                        arm_target = previous_arm.copy()
                        arm_target[:count] = solved
                        issued_pad[i, :3, 3] = new_p
                        issued_pad[i, :3, :3] = new_r
                        fixed_stance_resolved[i] = True
                    else:
                        arm_target = previous_arm.copy()
                        arm_target[:count] = _step_arm
                else:
                    # still walking: step toward the solve, keep continuity
                    arm_target = previous_arm.copy()
                    arm_target[:count] = _step_arm
        else:
            arm_target = q_plan[i]
        if not seat_wait[i]:
            seat_descent = 0.
        if (seat_wait[i] and not force_seat_solve and not current_auth and right_holding and seat_descent < .008
                and bilateral_substeps[i-1] >= np.ceil(.6*steps[i-1])
                and not support_collision_substeps[i-1]
                and held_support_impulse[i-1] < support_fraction*mass*9.81*steps[i-1]/250):
            if seat_kinematics is None:
                seat_kinematics = _build_scene()
                scratch_keys = {joint.get_name(): j for j,joint in enumerate(seat_kinematics[1].get_active_joints())}
                scratch_arm_idx = [scratch_keys[joints[j].get_name()] for j in arm]
            scratch = seat_kinematics[1]
            scratch_q = scratch.get_qpos()
            scratch_q[scratch_arm_idx] = previous_arm
            scratch.set_root_pose(bp.se2_pose(*base_target))
            scratch.set_qpos(scratch_q)
            count = 6 if left_holding else 10
            indices, seed = scratch_arm_idx[:count], previous_arm[:count]
            old_p, old_r = bp._gripper_pad_fk(scratch, "right", indices, seed)
            dz = min(.0006, .008-seat_descent)
            seat_target_p = old_p - [0., 0., dz]
            lo = np.maximum(limits[:count,0], seed-np.deg2rad(2.))
            hi = np.minimum(limits[:count,1], seed+np.deg2rad(2.))
            solved = bp.limit_aware_resolve(scratch, "right", indices, seed,
                                            lo, hi, w_pos=42., w_ori=10.,
                                            target=(seat_target_p, old_r),
                                            **posture_cost)
            new_p, new_r = bp._gripper_pad_fk(scratch, "right", indices, solved)
            if new_p[2] < old_p[2] and np.linalg.norm(new_p-seat_target_p) < .0003:
                arm_target = previous_arm.copy()
                arm_target[:count] = solved
                issued_pad[i,:3,3] = new_p
                issued_pad[i,:3,:3] = new_r
                seat_descent += old_p[2]-new_p[2]
        seat_descent_mm[i] = seat_descent*1000
        arm_bound = np.deg2rad(joint_step_max)*scale
        issued_arm[i] = previous_arm + np.clip(arm_target-previous_arm, -arm_bound, arm_bound)
        issued_arm[i] = np.clip(issued_arm[i], limits[:, 0], limits[:, 1])
        reserve_left = bool(getattr(args, "reserve_passive_release_joints", False) and guard_release)
        passive_left = (
            getattr(args, "refit_passive_wrist", False) and i and (not terminal or reserve_left) and left_valid[i]
            and not left_holding and not bilateral_left[i-1]
            and (len(plans) < 2 or not plans[1].holder[i])
            and seat_kinematics is not None and (measured_seed or fixed_stance_resolved[i]))
        if passive_left:
            # The active-hand correction may change the shared torso. Refit the
            # free left arm in that same commanded base/torso, without changing either.
            scratch = seat_kinematics[1]
            scratch_q = scratch.get_qpos()
            scratch_q[scratch_arm_idx] = issued_arm[i]
            scratch.set_root_pose(bp.se2_pose(*issued_base[i]))
            scratch.set_qpos(scratch_q)
            left_indices = scratch_arm_idx[10:]
            left_now = issued_arm[i, 10:].copy()
            left_low = np.maximum(limits[10:, 0], previous_arm[10:] - arm_bound)
            left_high = np.minimum(limits[10:, 1], previous_arm[10:] + arm_bound)
            posture = {}
            if reserve_left:
                left_low, left_high, reserve = passive_release_bounds(
                    limits[10:], previous_arm[10:], q_actual[i-1, arm[10:]], arm_bound, substeps)
                left_now = np.clip(previous_arm[10:], left_low, left_high)
                issued_arm[i, 10:] = left_now
                posture = dict(posture_reference=left_now, posture_weight=solve_options["w_cont"])
                passive_release_reserves.append((i, reserve.copy()))
            left_seed = np.clip(q_actual[i-1, arm[10:]], left_low, left_high)
            goal_p, goal_r = pad_left[i, :3, 3], pad_left[i, :3, :3]
            solved = bp.limit_aware_resolve(
                scratch, "left", left_indices, left_seed, left_low, left_high,
                w_pos=42., w_ori=w_ori, target=(goal_p, goal_r), **posture)
            nominal_p, nominal_r = bp._gripper_pad_fk(scratch, "left", left_indices, left_now)
            solved_p, solved_r = bp._gripper_pad_fk(scratch, "left", left_indices, solved)
            before = 42.**2 * np.sum((nominal_p-goal_p)**2) + w_ori**2 * np.sum((nominal_r-goal_r)**2)
            after = 42.**2 * np.sum((solved_p-goal_p)**2) + w_ori**2 * np.sum((solved_r-goal_r)**2)
            if after < before:
                issued_arm[i, 10:] = solved
                passive_wrist_refit_rows.append(int(frames[i]))
        arm_delta = issued_arm[i] - previous_arm
        lift_transition = i < lift_retime_end
        if lift_transition or (args.carry_path == "source" and carry_permitted_rows[i] and not carry_lower_settled):
            # Extend this row while preserving its planned endpoint and the 250 Hz clock.
            torso_step = np.degrees(np.max(abs(lrt.torso_link_pitch(arm_delta[6:9]))))
            arm_step = np.degrees(np.max(abs(arm_delta)))
            arm_step_budget = .5*joint_step_max
            positive_margin = tracking_margin[tracking_margin > 0.]
            torso_step_budget = float(positive_margin.min()) if len(positive_margin) else arm_step_budget
            ratio = max(1., arm_step/arm_step_budget, torso_step/torso_step_budget)
            # Minimum-jerk timing is stationary in velocity and acceleration at both waypoints.
            peak_ratio = 1.875 if lift_transition else 1.
            lift_extra_substeps[i] = int(np.ceil(substeps*(peak_ratio*ratio-1.)))
            substeps += lift_extra_substeps[i]
            steps[i] = substeps
            physics_frame_offsets[i+1] = physics_frame_offsets[i] + substeps
        preserve_carry_row = preserve_carry and carry_permitted_rows[i] and i < carry_hover_row
        if ((args.carry_corridor or args.auto_grasp or preserve_carry_row) and i and carrying
                and carry_anchor is not None and not carry_lower_settled):
            carry_robot.set_root_pose(bp.se2_pose(*previous_base))
            previous_command, _ = bp._gripper_pad_fk(carry_robot, "right", carry_arm, previous_arm)
            lag = np.linalg.norm(actual_pad[i-1, :3, 3] - previous_command)
            budget = base_step_xy
            if preserve_carry_row:
                stride = np.linalg.norm(target_position - right_task_pad[i-1, :3, 3])
                # Give tracking extra time when lag exceeds the next source
                # step. One physical tick of the existing command limit avoids
                # dividing by an almost stationary waypoint.
                budget = np.clip(stride, base_step_xy / substeps, base_step_xy)
            ratio = np.clip(lag / budget, 1., 2.)
            carry_feedback_extra_substeps[i] = int(np.ceil(substeps * (ratio - 1.)))
            substeps += carry_feedback_extra_substeps[i]
            steps[i] = substeps
            physics_frame_offsets[i+1] = physics_frame_offsets[i] + substeps
        transport_confirmed[i] = carry_permitted_rows[i] and np.linalg.norm(base_delta) > 1e-9
        release_drive_rows[i] = current_auth and desired_width > commanded_width
        if current_auth and desired_width > commanded_width and open_reference is None:
            open_reference = q_actual[i-1, fingers].copy()
        left_load = 0.
        left_clear_steps = 0
        left_asked = float(np.max(grip_left[i])) if grip_left is not None and left_valid[i] else float(np.max(left_command))
        left_current_auth = bool(i and authorized_left[i-1] and support == support_ids[i-1]
                                 and base_settled[i])
        left_gate = left_gates.setdefault(support, ReleaseGate(args.stable_support_frames)) if support and grip_left is not None else None
        if executed_grip_left is not None:
            executed_grip_left[i] = np.nan  # No active left-finger command on an unobserved row.
        if grip_left is not None and left_valid[i]:
            desired_left = grip_left[i]
            if len(plans) > 1 and plans[1].holder[i]:
                desired_left = np.minimum(desired_left, plans[1].aperture[i])
                left_asked = float(np.max(desired_left))
            if not base_settled[i]:
                desired_left = np.maximum(desired_left, left_command)
            if left_holding and left_asked > max(left_command) and not left_current_auth:
                desired_left = left_command
            if left_current_auth and left_asked > max(left_command) and left_open_reference is None:
                left_open_reference = q_actual[i-1, left_fingers].copy()
            for col, (j, value) in enumerate(zip(left_fingers, desired_left)):
                bounds = joints[j].get_limits()[0]
                issued_value = float(np.clip(value, *bounds))
                joints[j].set_drive_target(issued_value)
                executed_grip_left[i, col] = issued_value
            left_command = np.asarray(desired_left).copy()
        if unloading and current_auth and desired_width > commanded_width and not release_started:
            jaw_command = q_actual[i-1, fingers].copy()
            release_started = True
        if args.settled_release and not (unloading or supported_unload):
            for j in fingers:
                joints[j].set_drive_property(stiffness=finger_stiffness, damping=120., force_limit=28.)
                drive_stiffness[j], drive_damping[j], drive_force_limit[j] = finger_stiffness, 120., 28.
        for j in fingers:
            joints[j].set_drive_target(desired_width)
        executed_grip[i] = desired_width
        release_jaw_targets[i] = desired_width
        drive_axes, drive_start, drive_delta = arm, previous_arm, arm_delta
        if coordination is not None:
            nominal = np.r_[issued_arm[i], q[left]] if len(arm) == 10 else issued_arm[i]
            destination = carry_release_row
            if destination < 0 and lifted_this_grasp and right_holding:
                destination = next((k for k in sorted(requested_open) if k >= i), -1)
            remaining = (max(0, destination - i) / playback_fps
                         if i and destination >= 0 and right_holding and lifted_this_grasp else np.inf)
            coordinated_start, drive_end = coordination.command(
                nominal, issued_base[i] + base_offset, actual_object[i-1,:3,3] if i else reference[0,:3,3],
                remaining, substeps/250., arm_bound, 1.875 if lift_transition else 1.)
            if coordination.started:
                drive_axes, drive_start = coordination_axes, coordinated_start
                drive_delta = drive_end - drive_start
        for sub in range(int(substeps)):
            u = (sub+1)/substeps
            if lift_transition:
                progress = u**3*(10.+u*(-15.+6.*u))
                derivative = 30.*u*u*(1.-u)**2
            else:
                progress, derivative = u, 1.
            arm_velocity = drive_delta*250/substeps*derivative
            base_velocity = base_delta*250/substeps*derivative
            for j, value, velocity in zip(drive_axes, drive_start + drive_delta*progress, arm_velocity):
                joints[j].set_drive_target(float(value))
                joints[j].set_drive_velocity_target(float(velocity))
            for j, value, velocity in zip(planar, previous_base+base_delta*progress+base_offset,
                                          base_velocity):
                joints[j].set_drive_target(float(value))
                joints[j].set_drive_velocity_target(float(velocity))
            if unloading or supported_unload:
                transfer_steps += 1
                transfer_progress = min(1., transfer_steps/transfer_count)
                # Once the support carries the object, taper inward force to its weight.
                force_limit = 28.**(1.-transfer_progress)*(mass*9.81)**transfer_progress
                release_finger_force_n[i] = force_limit
                for j in fingers:
                    joints[j].set_drive_property(stiffness=finger_stiffness, damping=120., force_limit=force_limit)
                    drive_stiffness[j], drive_damping[j], drive_force_limit[j] = finger_stiffness, 120., force_limit
                if release_started:
                    jaw_command += np.clip(desired_width-jaw_command, 0., release_jaw_step)
                    for j, position in zip(fingers, jaw_command):
                        joints[j].set_drive_target(float(position))
                    release_jaw_targets[i] = jaw_command
            elif support_unload_enabled:
                transfer_steps = max(0, transfer_steps-1)
            if record_issued_drives:
                issued_drive_targets.append(
                    [float(np.asarray(j.get_drive_target()).reshape(-1)[0]) for j in joints])
                issued_drive_velocity_targets.append(
                    [float(np.asarray(j.get_drive_velocity_target()).reshape(-1)[0]) for j in joints])
                issued_drive_stiffness.append(drive_stiffness.copy())
                issued_drive_damping.append(drive_damping.copy())
                issued_drive_force_limit.append(drive_force_limit.copy())
                issued_drive_source_row.append(i)
                issued_drive_substep_in_frame.append(sub)
            rg.step_sim(scene, robot)
            sub_fingers = set()
            sub_left = set()
            sub_load = 0.
            robot_hit_support = False
            hit_links = set()
            self_contact_pairs = set()
            ground_hit = False
            has_other_object_contact = False
            substep_support_impulse = {name: 0. for name in supports}
            substep_finger_impulse = np.zeros(2)
            if record_issued_drives:
                substep_left_finger_impulse = np.zeros(2)
            for contact in scene.get_contacts():
                a, b = (body.get_entity().get_name() for body in contact.bodies)
                contact_impulse = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
                if contact_impulse <= 1e-6:
                    continue
                if object_id not in (a, b):
                    if (a in robot_links and b in supports) or (b in robot_links and a in supports):
                        robot_hit_support = True
                        hit_links.add(f"{a}@{b}" if a in robot_links else f"{b}@{a}")
                    elif a in robot_links and b in robot_links and a != b:
                        # task 1 (shared Stage 2): 物理自碰记录 (add-only, 不改执行)。
                        self_contact_pairs.add(tuple(sorted((a, b))))
                    continue
                other = b if a == object_id else a
                if withdrawal_seen and other in robot_links:
                    post_release_contacts.append(dict(
                        source_frame=int(frames[i]), substep_in_frame=sub+1,
                        sim_time_s=float(physics_frame_offsets[i] + sub + 1)/250,
                        robot_link=other, impulse_ns=contact_impulse))
                ground_hit |= other == "ground"
                if other in supports:
                    load_points = [point for point in contact.points
                                   if abs(float(point.normal[2])) > .8 and abs(float(point.impulse[2])) > 1e-6]
                    vertical = sum(abs(float(point.impulse[2])) for point in load_points)
                    if terminal_transfer_row and other == support:
                        vertical = max(0., (1 if a == object_id else -1) * sum(
                            float(point.impulse[2]) for point in contact.points))
                    substep_support_impulse[other] += vertical
                    frame_load[other] += vertical
                    if verify_signed_release_support and other == release_open_support:
                        signed_release_support += (1 if a == object_id else -1) * sum(
                            float(point.impulse[2]) for point in contact.points)
                    if load_points:
                        frame_support_height[other] = max(
                            frame_support_height[other], *(float(point.position[2]) for point in load_points))
                    if other == support:
                        sub_load += vertical
                if other in finger_links:
                    sub_fingers.add(other)
                    substep_finger_impulse[right_finger_index[other]] += sum(
                        float(np.linalg.norm(point.impulse)) for point in contact.points)
                    if execution_seed is not None:
                        impulse = sum(abs(float(np.dot(point.impulse, point.normal)))
                                      for point in contact.points)
                        grasp_normal_force_n[i, right_finger_index[other]] += impulse * 250 / substeps
                elif other in left_finger_links:
                    sub_left.add(other)
                    if record_issued_drives:
                        substep_left_finger_impulse[left_finger_index[other]] += contact_impulse
                elif other != support:
                    has_other_object_contact = True
            if record_issued_drives:
                issued_drive_measured_qpos.append(robot.get_qpos().copy())
                issued_drive_measured_qvel.append(robot.get_qvel().copy())
                issued_drive_measured_object_pose.append(body.get_pose().to_transformation_matrix().copy())
                issued_drive_measured_object_linear_velocity.append(
                    np.asarray(object_dynamic.get_linear_velocity()).copy())
                issued_drive_measured_object_angular_velocity.append(
                    np.asarray(object_dynamic.get_angular_velocity()).copy())
                issued_drive_support_impulse.append([substep_support_impulse[name] for name in supports])
                issued_drive_finger_impulse.append(substep_finger_impulse.copy())
                issued_drive_left_finger_impulse.append(substep_left_finger_impulse)
                issued_drive_support_collision.append(robot_hit_support)
                issued_drive_self_collision.append(bool(self_contact_pairs))
                issued_drive_bilateral_contact.append(finger_links <= sub_fingers)
            ground_contact[i] += int(ground_hit)
            finger_contacts.update(sub_fingers)
            if finger_links <= sub_fingers:
                bilateral_substeps[i] += 1
                if not robot_hit_support:
                    held_support_impulse[i] += sub_load
            if left_finger_links <= sub_left:
                bilateral_left[i] += 1
                if not robot_hit_support:
                    left_load += sub_load
            if sub_load > 1e-6 and not sub_left and not sub_fingers and not has_other_object_contact:
                left_clear_steps += 1
            if sub_load > 1e-6 and not sub_fingers and not sub_left and not has_other_object_contact:
                support_only_substeps[i] += 1
            if unloading:
                angular = np.linalg.norm(object_dynamic.get_angular_velocity())
                speed = np.linalg.norm(object_dynamic.get_linear_velocity()) + object_radius*angular
                axis = body.get_pose().to_transformation_matrix()[:3, 2]
                seat_axis = scene_supported_reference[placement_request[i], :3, 2]
                stable_step = (sub_load > 1e-6 and not robot_hit_support
                               and axis @ seat_axis >= seat_alignment_cos
                               and speed*stability_horizon_s <= rest_span_m)
                seated_stable_steps = seated_stable_steps + 1 if stable_step else 0
                release_stable_steps[i] = seated_stable_steps
            support_collision_substeps[i] += int(robot_hit_support)
            if robot_hit_support:
                support_collision_links[i] |= hit_links
            if self_contact_pairs:
                self_collision_substeps[i] += 1
                self_collision_links[i] |= self_contact_pairs
        bilateral = bilateral_substeps[i] > 0
        threshold = support_fraction*mass*9.81*int(substeps)/250
        # Capture the last actually loaded support as the grasp starts.
        if not right_holding and right_contact_steps == 0:
            loaded = max(frame_load, key=frame_load.get, default="")
            if loaded and frame_load[loaded] >= threshold:
                origin, origin_height = loaded, frame_support_height[loaded]
        right_contact_steps = (right_contact_steps + bilateral_substeps[i]
                               if bilateral_substeps[i] >= np.ceil(.6*substeps) else 0)
        right_holding |= right_contact_steps >= _hold_min
        for name in supports:
            support_impulse[name][i] = frame_load[name]
        actual_object[i] = body.get_pose().to_transformation_matrix()
        object_linear_velocity[i] = object_dynamic.get_linear_velocity()
        object_angular_velocity[i] = object_dynamic.get_angular_velocity()
        origin_sup[i] = origin
        if collision_vertices is not None and np.isfinite(origin_height):
            pose = actual_object[i]
            bottom = float(np.min(collision_vertices @ pose[2, :3])) + pose[2, 3]
            _obj_clearance_mm[i] = (bottom-origin_height)*1000.
        if local_clearance is not None:
            carry_local_clearance_mm[i] = local_clearance(actual_object[i], actual_object[i-1] if i else None)
        actual_pad[i] = pad_link.entity.get_pose().to_transformation_matrix()
        actual_pad[i, :3, 3] += actual_pad[i, :3, 0] * rg.PAD_FWD
        if actual_pad_left is not None:
            actual_pad_left[i] = left_link.entity.get_pose().to_transformation_matrix()
            actual_pad_left[i, :3, 3] += actual_pad_left[i, :3, 0] * rg.PAD_FWD
        if trial:
            slip_mm = seating_mm = airborne_mm = None
            trial_bilateral = bilateral_substeps[i] >= np.ceil(.6*substeps)
            if i >= close_idx and trial_bilateral:
                grip_pose = np.linalg.solve(actual_object[i], actual_pad[i])
                if trial_start_pad is None:
                    trial_start_pad = grip_pose
                    trial_first_contact = int(frames[i])
                slip_mm = float(np.linalg.norm(grip_pose[:3, 3]-trial_start_pad[:3, 3])*1000.)
                airborne_now = (_obj_clearance_mm[i] > 0. and not ground_contact[i]
                                and all(load < _detach_frac*threshold for load in frame_load.values()))
                if airborne_now and trial_airborne_pad is None:
                    trial_airborne_pad = grip_pose
                    trial_airborne_start = int(frames[i])
                if trial_airborne_pad is None:
                    seating_mm = slip_mm
                else:
                    trial_airborne_bilateral &= airborne_now
                    airborne_mm = float(np.linalg.norm(
                        grip_pose[:3, 3]-trial_airborne_pad[:3, 3])*1000.)
            elif trial_airborne_pad is not None:
                trial_airborne_bilateral = False
            trial_rows.append(dict(source_frame=int(frames[i]), held_substeps=int(bilateral_substeps[i]),
                                   grip_width_m=float(desired_width), grasp_slip_mm=slip_mm,
                                   seating_slip_mm=seating_mm, airborne_slip_mm=airborne_mm,
                                   clearance_mm=float(_obj_clearance_mm[i]) if np.isfinite(_obj_clearance_mm[i]) else None,
                                   base_settled=bool(base_settled[i]),
                                   lift_commanded=bool(initial_lift_rows[i])))
        q_actual[i] = robot.get_qpos()
        if measured_head_link is not None:
            measured_head_pose[i] = measured_head_link.get_entity_pose().to_transformation_matrix()
        measured_base[i+1] = q_actual[i, planar] - base_offset
        landed_at_station = station_ready(measured_base[max(0, i+1-dwell_rows):i+2],
                                          issued_base[i], goal, base_step_xy, base_step_yaw)
        measured_opening[i] = open_reference is not None and measured_jaw_opening(
            q_actual[i, fingers], open_reference, release_open_width)
        key = (object_id, support)
        withdrawal_clear = bool(current_auth and measured_opening[i] and not finger_contacts
                                and frame_load.get(support, 0.) >= threshold
                                and support_only_substeps[i] == substeps)
        if verify_signed_release_support and release_open_latched:
            # The authorized command is already latched. After actual opening,
            # a rough seat can support the object via inclined contact normals.
            withdrawal_clear = bool(
                measured_opening[i] and support == release_open_support
                and object_id == release_open_object and base_settled[i]
                and not finger_contacts and not support_collision_substeps[i]
                and signed_release_support >= threshold and support_only_substeps[i] == substeps)
        if guard_release:
            physical_gap = np.linalg.norm(actual_pad[i, :3, 3] - actual_object[i, :3, 3]) - object_radius
            withdrawal_clear &= physical_gap >= 2.*rg.PAD_FWD and not support_collision_substeps[i]
            clean = (withdrawal_clear or withdrawal_seen) and support == release_open_support and (
                support_only_substeps[i] == substeps and not support_collision_substeps[i] and not ground_contact[i])
            if clean and not rest_before_rejoin_verified:
                if rest_check_start < 0:
                    rest_check_start = i
                check = slice(rest_check_start, i+1)
                rest_before_rejoin_verified = independent_rest_window(
                    steps[check], np.ones(i+1-rest_check_start, dtype=bool),
                    actual_object[check, :3, 3], rest_span_m) is not None
            elif not clean:
                rest_check_start = -1
        withdrawal[i] = withdrawal_clear
        if release_source_rows[i] >= 0 and guarded_rejoin_rows[i]:
            goal_pad = source_pad[release_source_rows[i]].copy()
            goal_pad[2, 3] += release_source_support_lift_m[i]
            measured = actual_pad[i]
            release_source_reached[i] = (
                np.linalg.norm(measured[:3, 3] - goal_pad[:3, 3]) <= base_step_xy
                and Rotation.from_matrix(measured[:3, :3].T @ goal_pad[:3, :3]).magnitude() <= base_step_yaw
                and support_only_substeps[i] == substeps and not support_collision_substeps[i]
                and not (self_collision_links[i] - finger_pair_contacts) and not ground_contact[i])
        if left_gate is not None:
            if bilateral_left[i] >= np.ceil(.6*substeps):
                left_contact_steps += substeps
                left_holding |= left_contact_steps >= 12
            else:
                left_contact_steps = 0
            measured_opening_left[i] = (left_open_reference is not None
                                        and np.all(q_actual[i, left_fingers] > left_open_reference + .001))
            left_clear = bool(left_current_auth and measured_opening_left[i]
                              and left_clear_steps == substeps and frame_load[support] >= threshold)
            # A deliberate aperture increase after a verified left hold requests release.
            # The right and left gates consume independent finger evidence.
            left_open_intent = left_holding and left_asked > max(left_command) + .001
            authorized_left[i] = left_gate.update(i, left_open_intent, left_asked, support,
                                                  left_load if landed_at_station else 0., threshold,
                                                  bilateral_left[i] > 0, left_clear)
            if left_clear:
                left_holding = False
                left_open_reference = None
        thresholds = {key: threshold}
        release_ready = placing and landed_at_station and not support_collision_substeps[i]
        if terminal and release_ready:
            footprint = release_vertices @ actual_object[i, :3, :3].T + actual_object[i, :3, 3]
            release_ready = _support_seat_surface(footprint, supports[support])[1]
        loads = {key: held_support_impulse[i] if release_ready else 0.}
        bilateral_map = {key: bilateral and right_holding}
        release_intent = bool(lifted_this_grasp and i in requested_open and support in supports)
        if execution_seed is not None:
            release_intent = bool(lifted_this_grasp and i >= release_idx and not withdrawal_seen
                                  and support == declared_handoff["target_support"])
        auth = gate.update(i, loads, thresholds, bilateral_map, withdrawal_clear,
                           release_intent=release_intent,
                           effective_support=effective_support_overrides.get(i))
        authorized[i] = auth
        if withdrawal_clear:
            if args.settled_release:
                retreat_origin = actual_pad[i].copy()
            if args.evidence_withdrawal_rejoin:
                withdrawal_rebase = actual_pad[i] @ np.linalg.inv(source_pad[i])
                withdrawal_rejoin_start = i + 1
                branch_target = None
                branch_target_row = None
            seat_hold_support = None
            right_holding = False
            withdrawal_seen = True
            open_reference = None
            carry_anchor_released = carry_anchor is not None
            physical_rearm_used = False
            if same_support_carry:
                same_support_carry = False
                same_support_seat = None
                carry_release_row = -1
                carry_destination_base = None
            carrying = lifted_this_grasp = False
            _detach_run = 0
            right_contact_steps = 0
            origin, origin_height = support, frame_support_height[support]
        elif (withdrawal_seen and post_release_grasp_pending and right_holding
              and bilateral):
            regrasp_contact[i] = True
            withdrawal_seen = False
            post_release_grasp_pending = False
        commanded_width = desired_width

    coordination_trace = {}
    if coordination is not None:
        commands = np.asarray(coordination.commands)
        coordination_trace = dict(coordination_joint_indices=np.asarray(coordination_axes),
                                  coordination_commands_rad=commands, coordination_level=coordination.levels,
                                  nominal_arm_targets=issued_arm.copy())
        issued_arm[:] = commands[:, :len(arm)]
    if pink_worker is not None:
        pink_worker.close()

    # round5 四层误差 (add-only): 逐帧 FK(下发命令) —— L1 目标 = source_pad(pair),
    # L2 IK = plan_position_error_mm(FK(q_plan, 计划底盘) 对 L1), L3 下发 =
    # command_pad_fk(FK(issued_arm, issued_base)), L4 实测 = actual_pad。
    # scratch 约定与落座通道一致: root = se2_pose(相对底盘), planar 关节保持 0。
    fk_scene, fk_robot = _build_scene(planar_base=True)
    fk_link = fk_robot.find_link_by_name("right_gripper_link")
    fk_q = fk_robot.get_qpos()
    fk_arm_idx = list(arm)
    command_pad_fk = np.empty_like(actual_pad)
    for i in range(n):
        fk_robot.set_root_pose(bp.se2_pose(issued_base[i, 0], issued_base[i, 1], issued_base[i, 2]))
        fk_q[fk_arm_idx] = issued_arm[i]
        fk_robot.set_qpos(fk_q)
        command_pad_fk[i] = fk_link.entity.get_pose().to_transformation_matrix()
        command_pad_fk[i, :3, 3] += command_pad_fk[i, :3, 0] * rg.PAD_FWD
    # FP-FIX (bug B): commanded_pad(=issued_pad) was only rewritten at a few adoption
    # points (fixed-stance seat-hold solve) and otherwise stayed = pair target
    # (pad.copy() at init) —— it recorded the *target reference*, not the drive the
    # substep loop actually dispatched.  The real dispatch walks per frame toward
    # issued_arm[i] on issued_base[i] (set_drive_target in the substep loop, _drv /
    # _issued_step), whose FK is command_pad_fk above.  Rewrite issued_pad (=the
    # recorded commanded_pad) from that FK so the record reflects the actual dispatch.
    issued_pad = command_pad_fk
    _fk_cmd_target = np.linalg.norm(command_pad_fk[:, :3, 3] - source_pad[:, :3, 3], axis=1) * 1000.
    _fk_act_cmd = np.linalg.norm(actual_pad[:, :3, 3] - command_pad_fk[:, :3, 3], axis=1) * 1000.
    _act_target = np.linalg.norm(actual_pad[:, :3, 3] - source_pad[:, :3, 3], axis=1) * 1000.
    _win = acquire_lock.astype(bool)
    _layers = {}
    for _name, _arr in (("target_to_ik_plan", np.asarray(pos_error)),
                        ("ik_plan_to_command_fk", _fk_cmd_target),
                        ("command_fk_to_measured", _fk_act_cmd),
                        ("target_to_measured", _act_target)):
        _sel = _arr[_win] if _win.any() else _arr
        _layers[_name] = dict(
            window_p50_mm=float(np.percentile(_sel, 50)) if len(_sel) else 0.,
            window_p95_mm=float(np.percentile(_sel, 95)) if len(_sel) else 0.,
            whole_run_p95_mm=float(np.percentile(_arr, 95)))

    events = np.flatnonzero(authorized & ~np.r_[False, authorized[:-1]])
    opened = measured_opening & release_open_latched_rows
    measured_releases = np.flatnonzero(opened & ~np.r_[False, opened[:-1]])
    regrasp_cycles = []
    for event in events:
        withdrawn = np.flatnonzero(withdrawal[event+1:])
        if len(withdrawn):
            withdrawn_at = event + 1 + int(withdrawn[0])
            regrasped = np.flatnonzero(regrasp_contact[withdrawn_at+1:])
            if len(regrasped):
                regrasp_cycles.append([int(frames[event]), int(frames[withdrawn_at]),
                                       int(frames[withdrawn_at+1+regrasped[0]])])
    # 撤手后 ≥1s 放稳 (shared Stage 2 verification, task 4): for each release event,
    # measure from the first withdrawal-clear frame whether the released object rests on
    # its planar support with point-to-point motion <=5 mm for >=1 source second, with
    # no robot-support collision and no re-grasp during the window.
    rest_rows = []
    rest_support_ids = support_ids.copy()
    for row, name in effective_support_overrides.items():
        rest_support_ids[row] = name
    for event in events:
        wd = np.flatnonzero(withdrawal[event+1:])
        if not len(wd):
            continue
        start = event + 1 + int(wd[0])
        window_end = start + int(max(1, round(1.0*playback_fps)))
        if window_end > n:
            window_end = n
        # Settling may briefly interrupt support after the hand clears. Search
        # only this release episode, then require a full uninterrupted second.
        tail = slice(start, n)
        interrupted = np.flatnonzero(regrasp_contact[tail] | (rest_support_ids[tail] != rest_support_ids[event]))
        episode_end = start + int(interrupted[0]) if len(interrupted) else n
        episode = slice(start, episode_end)
        stable = independent_rest_window(
            steps[episode], (support_only_substeps[episode] == steps[episode])
            & (support_collision_substeps[episode] == 0),
            actual_object[episode, :3, 3], rest_span_m)
        if stable is not None:
            start, window_end = start + stable[0], start + stable[1]
        window_substeps = int(steps[start:window_end].sum())
        if window_substeps < 250:
            continue
        pose_span = np.linalg.norm(np.ptp(actual_object[start:window_end, :3, 3], axis=0))
        supported = np.array([support_only_substeps[k] == steps[k] for k in range(start, window_end)])
        no_collide = np.all(support_collision_substeps[start:window_end] == 0)
        no_regrasp = not np.any(regrasp_contact[start:window_end])
        rest_rows.append(dict(release_source_frame=int(frames[event]),
                              settle_start_source_frame=int(frames[start]),
                              settle_source_seconds=float(window_substeps/250.),
                              support_only_substeps=int(support_only_substeps[start:window_end].sum()),
                              position_span_mm=float(pose_span*1000),
                              support_only_all=bool(np.all(supported)),
                              no_robot_collision=bool(no_collide),
                              no_regrasp=bool(no_regrasp),
                              rested=bool(stable is not None)))
    # round5 硬门槛 (add-only): 按实际读回验约定硬限位, 不可行时如实报门槛。
    _actual_torso_deg = np.degrees(np.abs(lrt.torso_link_pitch(q_actual[:, torso[:3]])))
    _torso_max = _actual_torso_deg.max(axis=0)
    _soft_fix = dict(torso_soft_env=True, hard_pitch_project_calls=0,
                     torso_soft_tilt_weight=torso_tilt_weight, torso_swing_weight=torso_swing_weight,
                     hard_gate_torso_pitch_limit_deg=[float(v) for v in pitch_limit])
    _arm_actual = q_actual[:, arm]
    _margin_deg = np.minimum(_arm_actual - limits[:, 0], limits[:, 1] - _arm_actual).min(0) * 180. / np.pi
    _gate_self_frames = [int(i) for i in range(n) if self_collision_links[i] - finger_pair_contacts]
    def locked_step_violation(base_history):
        step = np.diff(base_history[:, :2], axis=0, prepend=base_history[:1, :2])
        return transport_lock & (np.linalg.norm(step, axis=1)*1000 > _premature_mm)

    unauthorized_issued = locked_step_violation(issued_base)
    unauthorized_measured = locked_step_violation(q_actual[:, planar])
    hard_gates = dict(
        torso_pitch_limit_deg=[float(v) for v in pitch_limit],
        torso_pitch_actual_max_deg=[float(v) for v in _torso_max],
        torso_pitch_within_hard_limits=bool(np.all(_torso_max <= pitch_limit)),
        joint_margin_min_deg=float(_margin_deg.min()),
        joint_margin_min_source_frame=int(frames[int(np.argmin(np.minimum(
            _arm_actual - limits[:, 0], limits[:, 1] - _arm_actual).min(1)))]),
        joint_limits_ok=bool(_margin_deg.min() >= 0.),
        self_collision_gate_frames=len(_gate_self_frames),
        self_collision_gate_note="同夹爪左右指对互碰按机械闭合单列, 不计入门槛帧 (原始计数见 robot_self_collision_frames)",
        robot_support_collision_frames=int((support_collision_substeps > 0).sum()),
        bilateral_hold_confirmation_frames=int((bilateral_substeps >= max(1, int(np.ceil(_hold_min / 2.)))).sum()),
        lift_confirmed=ever_lifted,
        transport_confirmed_rows=int(transport_confirmed.sum()),
        premature_transport_rows=int((unauthorized_issued | unauthorized_measured).sum()),
        blocked_plan_transport_rows=int(premature_transport.sum()),
        unauthorized_issued_transport_rows=int(unauthorized_issued.sum()),
        unauthorized_measured_transport_rows=int(unauthorized_measured.sum()),
        release_events=int(len(measured_releases)),
        release_authorization_events=int(len(events)),
        release_required_load_bearing=True,
        settle_rest_verified=int(sum(1 for r in rest_rows if r["rested"])),
        **_soft_fix,
    )
    actual_pair = np.linalg.inv(actual_pad) @ actual_object
    target_pair = np.linalg.inv(pad) @ reference
    pair_error = np.linalg.norm(actual_pair[:, :3, 3]-target_pair[:, :3, 3], axis=1)
    auxiliary = {} if actual_pad_left is None else dict(
        actual_pad_left=actual_pad_left, target_pad_left=pad_left, left_pad_valid=left_valid,
        source_pad_left=source_pad_left)
    if executed_grip_left is not None:
        auxiliary["executed_grip_left"] = executed_grip_left
    policy_fields = dict(source_pad=source_pad, commanded_pad=issued_pad, right_task_pad=right_task_pad,
                         measured_rejoin_rows=measured_rejoin_rows,
                         approach_clearance_m=approach_clearance_m,
                         scene_supported_reference=scene_supported_reference,
                         scene_supported_angle_deg=scene_supported_angle_deg,
                         scene_supported_pose_rows=scene_supported_pose_rows,
                         withdrawal_rejoin_rows=withdrawal_rejoin_rows,
                         guarded_rest_rows=guarded_rest_rows, guarded_rejoin_rows=guarded_rejoin_rows,
                         release_source_rows=release_source_rows, release_source_reached=release_source_reached,
                         release_source_support_lift_m=release_source_support_lift_m,
                         hand_task_scales=priority,
                         bilateral_substeps_left=bilateral_left, ground_contact_substeps=ground_contact,
                         authorized_release_left=authorized_left,
                         measured_opening_left=measured_opening_left, base_reference_station_phase=station_phase,
                         seat_hold_rows=seat_wait, seat_descent_mm=seat_descent_mm,
                         acquire_lock_rows=acquire_lock, transport_lock_rows=transport_lock,
                         pending_lift_rows=pending_lift_rows,
                         premature_transport_rows=premature_transport,
                         unauthorized_issued_transport_rows=unauthorized_issued,
                         unauthorized_measured_transport_rows=unauthorized_measured,
                         transport_authorized_rows=transport_authorized,
                         self_collision_substeps=self_collision_substeps,
                         live_carry_object_to_pad=live_carry_anchor,
                         live_carry_anchor_rows=live_carry_anchor_rows,
                         carry_plan_replanned_rows=carry_plan_replanned_rows,
        carry_hover_wait_rows=carry_hover_wait_rows,
        carry_lower_started_rows=carry_lower_started_rows)
    for name, plan in zip(("right", "left"), plans):
        policy_fields["held_plan_"+name] = plan.holder
        policy_fields["measured_grasp_anchor_"+name] = plan.measured_anchor
        policy_fields["command_grasp_anchor_"+name] = plan.command_anchor
    _cum_sim = np.cumsum(steps) / 250.0
    _sim_t0 = 0.0
    def _st(ridx):
        # source-frame index -> sim time at START of that frame (0 for first)
        i = int(np.searchsorted(frames, ridx))
        return float(_cum_sim[i - 1]) if i > 0 else 0.0
    source_time_frames = frames.astype(float)
    if terminal_rows:
        source_time_frames[original_count:] = frames[original_count - 1] + (
            np.arange(1, terminal_rows + 1) / (terminal_rows + 1))
    issued_drive_fields = {}
    if record_issued_drives:
        captured = len(issued_drive_targets)
        expected = int(steps.sum())
        if captured != expected:
            raise RuntimeError(f"issued-drive trace captured {captured}/{expected} executed substeps")
        issued_drive_fields = dict(
            issued_drive_schema_version=np.asarray(1, dtype=np.int16),
            issued_drive_joint_names=issued_drive_joint_names,
            issued_drive_modes=issued_drive_modes,
            issued_drive_targets=np.asarray(issued_drive_targets, dtype=float),
            issued_drive_velocity_targets=np.asarray(issued_drive_velocity_targets, dtype=float),
            issued_drive_stiffness=np.asarray(issued_drive_stiffness, dtype=float),
            issued_drive_damping=np.asarray(issued_drive_damping, dtype=float),
            issued_drive_force_limit=np.asarray(issued_drive_force_limit, dtype=float),
            issued_drive_source_row=np.asarray(issued_drive_source_row, dtype=np.int32),
            issued_drive_substep_in_frame=np.asarray(issued_drive_substep_in_frame, dtype=np.int32),
            issued_drive_time_s=np.arange(captured, dtype=float) * scene.get_timestep(),
            issued_drive_measured_qpos=np.asarray(issued_drive_measured_qpos, dtype=float),
            issued_drive_measured_qvel=np.asarray(issued_drive_measured_qvel, dtype=float),
            issued_drive_measured_object_pose=np.asarray(issued_drive_measured_object_pose, dtype=float),
            issued_drive_measured_object_linear_velocity_m_s=np.asarray(
                issued_drive_measured_object_linear_velocity, dtype=float),
            issued_drive_measured_object_angular_velocity_rad_s=np.asarray(
                issued_drive_measured_object_angular_velocity, dtype=float),
            issued_drive_support_impulse_ns=np.asarray(issued_drive_support_impulse, dtype=float),
            issued_drive_finger_impulse_ns=np.asarray(issued_drive_finger_impulse, dtype=float),
            issued_drive_left_finger_impulse_ns=np.asarray(issued_drive_left_finger_impulse, dtype=float),
            issued_drive_left_finger_names=np.asarray(list(left_finger_index), dtype="U64"),
            issued_drive_support_collision=np.asarray(issued_drive_support_collision, dtype=bool),
            issued_drive_self_collision=np.asarray(issued_drive_self_collision, dtype=bool),
            issued_drive_bilateral_contact=np.asarray(issued_drive_bilateral_contact, dtype=bool),
            issued_drive_support_names=np.asarray(list(supports), dtype="U64"),
            issued_drive_finger_names=np.asarray(
                [f"right_gripper_finger_link{i}" for i in (1, 2)], dtype="U64"),
            issued_drive_geometry_sha256=np.asarray(hashlib.sha256(geometry).hexdigest()),
            initial_robot_qpos=initial_robot_qpos,
            initial_robot_qvel=initial_robot_qvel,
            initial_robot_joint_names=issued_drive_joint_names,
            initial_object_pose=initial_object_pose,
            initial_object_linear_velocity_m_s=initial_object_linear_velocity,
            initial_object_angular_velocity_rad_s=initial_object_angular_velocity,
            physics_timestep_s=np.asarray(scene.get_timestep(), dtype=float))
    np.savez_compressed(out/"multicontact_trace.npz", **coordination_trace,
        loaded_pair_sha256=loaded_pair_sha256,
        head_ik_reference=head_reference, head_measured_pose=measured_head_pose, pink_acquire_rows=pink_calls,
        base_world_se2=q_actual[:, planar], base_world_se2_target=issued_base+base_offset,
        source_frames=frames, source_time_frames=source_time_frames,
        terminal_hold_rows=np.arange(n) >= original_count, physics_substeps=steps, source_fps=fps, playback_fps=playback_fps,
        sim_time_s=np.cumsum(steps)/250, actual_object=actual_object,
        object_linear_velocity_m_s=object_linear_velocity, object_angular_velocity_rad_s=object_angular_velocity,
        actual_pad=actual_pad, bilateral=bilateral_substeps > 0, authorized_release=authorized,
        bilateral_substeps=bilateral_substeps, held_support_impulse=held_support_impulse,
        support_only_substeps=support_only_substeps, support_collision_substeps=support_collision_substeps,
        measured_opening=measured_opening,
        release_event_indices=events, support_ids=support_ids,
        withdrawal_clear=withdrawal, regrasp_contact=regrasp_contact,
        support_impulse_by_name=np.array([support_impulse[k] for k in supports]),
        support_names=np.array(list(supports)), executed_grip=executed_grip,
        q_actual=q_actual, target_pair=target_pair, pair_position_error=pair_error,
        base_se2=q_actual[:, planar]-base_offset, base_se2_target=issued_base,
        arm_joint_indices=np.array(arm), arm_joint_targets=issued_arm,
        plan_position_error_mm=pos_error, plan_orientation_error_deg=ori_error,
        torso_soft_env=True, hard_pitch_project_calls=0,
        base_settled=base_settled, base_arrival_delayed_frames=base_delayed,
        released_rest_records=np.array(rest_rows, dtype=object),
        transport_confirmed_rows=transport_confirmed,
        fixed_stance_resolve_rows=fixed_stance_resolved,
        command_pad_fk=command_pad_fk,
        interaction_slow_windows=np.array(_slow_windows, dtype=object) if _slow_windows else None,
        interaction_slow_factor_rows=slow_factor_rows if _slow_on else None,
        object_clearance_mm=_obj_clearance_mm, origin_support_ids=origin_sup,
        carry_local_clearance_mm=carry_local_clearance_mm,
        carry_reference_clearance_mm=carry_reference_clearance_mm,
        carry_permitted_rows=carry_permitted_rows, placement_active_rows=placement_active_rows,
        release_drive_rows=release_drive_rows, release_open_latched_rows=release_open_latched_rows,
        release_slow_rows=release_slow_rows, release_stable_steps=release_stable_steps,
        measured_seat_rows=measured_seat_rows,
        authored_close_drive_rows=source_close_drive, initial_lift_command_rows=initial_lift_rows,
        authored_grasp_clearance_m=grasp_clearance_m, rehomed_station_rows=rehomed_station_rows,
        lift_extra_substeps=lift_extra_substeps,
        carry_feedback_extra_substeps=carry_feedback_extra_substeps,
        carry_clearance_guard_rows=carry_clearance_guard,
        carry_corridor_clearance_mm=carry_corridor_clearance_mm,
        carry_reference_source_frames=carry_reference_source_frames,
        release_finger_force_n=release_finger_force_n, release_jaw_targets_m=release_jaw_targets,
        release_jaw_request_m=release_jaw_request, release_execute_authorized=release_execute_authorized,
        release_jaw_measured_m=q_actual[:, fingers],
        grasp_normal_force_n=grasp_normal_force_n,
        release_open_reset_rows=release_open_reset_rows,
        post_release_grasp_window_rows=post_release_grasp_window_rows,
        carry_lift_correction_mm=carry_lift_correction_mm,
        **auxiliary, **policy_fields, **issued_drive_fields)
    collision_link_records = [{"index": int(i), "source_frame": int(frames[i]),
                               "links": sorted(support_collision_links[i])}
                              for i in range(n) if support_collision_links[i]]
    link_summary = {}
    for record in collision_link_records:
        for entry in record["links"]:
            link, support_name = entry.split("@", 1)
            item = link_summary.setdefault(link, {"supports": set(), "source_frames": set()})
            item["supports"].add(support_name)
            item["source_frames"].add(record["source_frame"])
    link_summary = {link: {"supports": sorted(item["supports"]), "source_frames": sorted(item["source_frames"])}
                    for link, item in sorted(link_summary.items())}
    (out/"support_collision_links.json").write_text(json.dumps(collision_link_records, indent=2)+"\n")
    (out/"post_release_object_contacts.json").write_text(json.dumps(post_release_contacts, indent=2)+"\n")
    self_collision_records = [{"index": int(i), "source_frame": int(frames[i]),
                               "links": sorted(self_collision_links[i])}
                              for i in range(n) if self_collision_links[i]]
    self_link_summary = {}
    for record in self_collision_records:
        for entry in record["links"]:
            # dict key must be JSON-serializable -> join the sorted link pair into a
            # string ("a@b"); the per-record links array keeps the pair as [a, b].
            key = "@".join(entry)
            item = self_link_summary.setdefault(key, {"source_frames": set()})
            item["source_frames"].add(record["source_frame"])
    self_link_summary = {link: {"source_frames": sorted(item["source_frames"])}
                         for link, item in sorted(self_link_summary.items())}
    (out/"self_collision_links.json").write_text(json.dumps(self_collision_records, indent=2)+"\n")
    result = dict(runtime="r1_multicontact", frames=n, physics_substeps=int(steps.sum()),
        source_fps=fps, playback_fps=playback_fps, simulation_seconds=float(steps.sum()/250),
        object_id=object_id, active_supports=sorted(active_supports),
        left_goal_frames=int(left_valid.sum()), base_reference_weight=w_base,
        scene_geometry_correction_applied=bool(use_scene_geometry),
        contact_policy=probe is not None, progressive_body_motion=bool(probe is not None and args.progressive_motion),
        optimized_motion_rows=optimized_motion_rows, station_reference_advance_rows=float((station_phase-np.arange(n)).max()),
        station_reference_change_mm=float(np.linalg.norm(base_ref[:,:2]-original_base_ref[:,:2], axis=1).max()*1000),
        probe_contact_windows={name: plan.source_windows for name, plan in zip(("right", "left"), plans)},
        bilateral_contact_frames_left=int((bilateral_left > 0).sum()),
        object_ground_contact_frames=int((ground_contact > 0).sum()),
        seat_hold_frames=int(seat_wait.sum()), seat_descent_max_mm=float(seat_descent_mm.max()),
        release_event_source_frames_left=frames[np.flatnonzero(authorized_left & ~np.r_[False, authorized_left[:-1]])].tolist(),
        ik_orientation_weight=w_ori,
        executed_torso_pitch_max_deg=np.degrees(np.abs(lrt.torso_link_pitch(q_actual[:,torso[:3]])).max(axis=0)).tolist(),
        release_event_source_frames=frames[measured_releases].tolist(),
        release_authorization_source_frames=frames[events].tolist(),
        regrasp_cycles=regrasp_cycles,
        bilateral_contact_frames=int((bilateral_substeps > 0).sum()),
        held_support_frames=int((held_support_impulse > 0).sum()),
        measured_open_source_frames=frames[np.flatnonzero(measured_opening & ~np.r_[False, measured_opening[:-1]])].tolist(),
        withdrawal_clear_source_frames=frames[np.flatnonzero(withdrawal)].tolist(),
        robot_support_collision_frames=int((support_collision_substeps > 0).sum()),
        robot_support_collision_links=link_summary,
        robot_self_collision_frames=int((self_collision_substeps > 0).sum()),
        robot_self_collision_links=self_link_summary,
        fixed_base=bool(args.fixed_base), base_settled_frames=int(base_settled.sum()),
        base_arrival_delayed_frames=int(base_delayed.sum()),
        second_pass_smoothed_rows=int(second_smoothed_rows),
        released_rest_records=rest_rows,
        released_rest_verified=int(sum(1 for r in rest_rows if r["rested"])),
        max_pair_translation_error_m=float(pair_error.max()),
        interaction_slow_enabled=bool(_slow_on),
        interaction_slow_segments=[[int(_w[0]), int(_w[1]), _w[2],
                                    float(max(0., _st(_w[1]) - _st(_w[0])))] for _w in _slow_windows],
        physics_gate_lift_clearance_mm=_lift_clearance_mm,
        physics_gate_lift_hold_mm=_lift_hold_mm,
        physics_gate_clearance_min_mm=float(np.nanmin(_obj_clearance_mm[_obj_clearance_mm < np.inf]).round(2))
            if np.any(_obj_clearance_mm < np.inf) else None,
        physics_gate_clearance_max_mm=float(np.nanmax(_obj_clearance_mm[_obj_clearance_mm < np.inf]).round(2))
            if np.any(_obj_clearance_mm < np.inf) else None)
    result["grasp_alignment"] = {k: v for k, v in grasp_alignment.items() if k != "unreachable_frames_indices"}
    result["grasp_alignment_unreachable_frames"] = int(grasp_alignment["unreachable_frames"])
    result["first_unreachable_grasp_source_frame"] = grasp_alignment["first_unreachable_source_frame"]
    result["transport_hold_violations"] = int(hold_open_violation)
    # task 1 (shared Stage 2): 计划的 IK 可行解筛选 (add-only 证据)。
    result["ik_feasibility"] = {k: v for k, v in ik_feas.items()}
    # task 2 (shared Stage 2): 运输门控证据 (add-only)。transport_lock_frames 是
    # 底盘被钉住、未按计划平移的帧; premature_transport_frames 是在未授权运输段内
    # 计划底盘单帧位移超过 premature_transport_tolerance_mm 的帧。
    result["head_reference_rows"] = int(np.isfinite(head_reference[:, 0]).sum())
    result["head_ik_rows"] = 0 if args.no_head_ik else result["head_reference_rows"]
    result["head_ik_uses_registered_xy"] = not args.no_head_ik and bool(np.isfinite(head_reference[:, 2]).any())
    result["source_camera_sha256"] = external_camera_sha
    if camera_observations is not None:
        result["source_camera_ik_enabled"] = not args.no_head_ik
        result["source_camera_observed_frames"] = int(camera_valid.sum())
        result["source_camera_only_after_verified_regrasp"] = protect_before_regrasp
        result["source_camera_regrasp_gate_opened"] = bool(regrasp_contact.any())
    if startup is not None:
        result["validated_startup_ik"] = startup_ik
    result["pink_acquire_ik_frames"] = frames[pink_calls].tolist()
    if result["head_reference_rows"]:
        mask = np.isfinite(head_reference[:, 0])
        forward = measured_head_pose[mask, :3, 2]
        measured_angles = np.arctan2(forward[:, 1:], np.column_stack(
            (forward[:, 0], np.linalg.norm(forward[:, :2], axis=1))))
        actual_error = measured_angles - head_reference[mask, :2]
        actual_error = np.abs(np.degrees(np.arctan2(np.sin(actual_error), np.cos(actual_error))))
        result["head_measured_error_p95_yaw_pitch_deg"] = np.quantile(actual_error, .95, axis=0).tolist()

    result["terminal_hold_rows"] = terminal_rows
    result["terminal_hold_seconds"] = float(steps[original_count:].sum() / 250.)
    result["pending_lift_frames"] = int(pending_lift_rows.sum())
    result["transport_lock_frames"] = int(transport_lock.sum())
    result["transport_lock_source_frames"] = frames[np.flatnonzero(transport_lock)].tolist()
    result["release_station_trials"] = release_station_trials
    if station_plan is not None:
        result["release_station_plan_sha256"] = station_plan_sha
        if verify_signed_release_support:
            result["post_open_support_force"] = "signed_world_vertical"
        if rebase_all_arrivals:
            result["other_arrival_grasps"] = other_arrival_grasps
        if defer_regrasp:
            result["deferred_regrasp"] = regrasp_evidence
            result["effective_support_overrides"] = effective_support_overrides
        if terminal_load_feedback:
            result["terminal_load_feedback_rows"] = terminal_load_rows
        result["release_station_plan_transitions"] = station_plan_transitions
    result["release_station_xy_offset_m"] = (None if args.release_station_xy_offset_m is None
                                             else [float(v) for v in args.release_station_xy_offset_m])
    result["release_station_xy_injections"] = release_station_xy_injections
    result["ik_object_gaze_phase"] = args.ik_object_gaze or "off"
    result["ik_object_gaze_enabled"] = bool(args.ik_object_gaze)
    result["continuous_seat_ik_enabled"] = bool(args.continuous_seat_ik)
    result["carry_slip_feedback_enabled"] = bool(args.carry_slip_feedback)
    result["premature_transport_tolerance_mm"] = _premature_mm
    result["premature_transport_frames"] = int(premature_transport.sum())
    result["premature_transport_source_frames"] = frames[np.flatnonzero(premature_transport)].tolist()
    result["transport_authorized_frames"] = int(transport_authorized.sum())
    result["transport_lock_source"] = lock_source
    # round5: 四层误差 (目标→IK→下发→实测) 与硬门槛块 (add-only)。
    result["execution_layers"] = _layers
    result["hard_gates"] = hard_gates
    result["soft_fix"] = _soft_fix
    result["fixed_stance_resolve_rows"] = int(fixed_stance_resolved.sum())
    result["transport_confirmed_rows"] = int(transport_confirmed.sum())
    result["station_search_err_mm"] = [round(v, 1) for v in station_search_errs]
    result["station_injected_spans"] = station_injected_spans
    result["station_injected_note"] = ("round8_station_fix: 抓取尝试段的 pre-warp pair "
                                       "base_reference_se2 为同一常值站位时, 冻结段钉注入站位, "
                                       "不再重搜 (station_search_err_mm 对这些段为空)")
    result["branch_transplants"] = int(branch_transplants)
    result["branch_walk_rows"] = int(branch_walk_rows)
    result["station_search_note"] = "抓取站位搜索用带躯干软代价的 IK，记录候选最优的最大指垫位置误差"
    result["transport_confirmed_note"] = "物理携物放行且最终下发底盘实际步进的行数"
    result["origin_support_ids_observed"] = sorted(set(origin_sup) - {""})
    result["release_drive_frames"] = int(release_drive_rows.sum())
    result["authored_station_reachability"] = acquisition_station_audit
    result["approach_clearance_corrected_frames"] = int(np.count_nonzero(approach_clearance_m > 0.))
    result["approach_clearance_max_mm"] = float(np.max(approach_clearance_m) * 1000.)
    result["scene_supported_goal_rows"] = int(scene_supported_pose_rows.sum())
    result["scene_supported_goal_max_angle_adjust_deg"] = float(np.max(scene_supported_angle_deg))
    result["withdrawal_rejoin_frames"] = int(withdrawal_rejoin_rows.sum())
    result["guarded_rest_rows"] = int(guarded_rest_rows.sum())
    result["guarded_rejoin_rows"] = int(guarded_rejoin_rows.sum())
    if getattr(args, "reserve_passive_release_joints", False):
        result["passive_release_joint_reserves"] = {
            "control_rows": [row for row, _ in passive_release_reserves],
            "degrees_by_row": [np.degrees(margin).tolist() for _, margin in passive_release_reserves],
        }
    result["continuous_release_rejoin_enabled"] = bool(getattr(args, "continuous_release_rejoin", False))
    result["measured_lock_rejoin_frames"] = int(measured_rejoin_rows.sum())
    result["carry_height_correction_frames"] = int(np.count_nonzero(carry_lift_correction_mm))
    if args.auto_grasp:
        result["carry_clearance_guard_source_frames"] = frames[carry_clearance_guard].tolist()
        result["measured_seat_source_frames"] = frames[measured_seat_rows].tolist()
    result["carry_hover_wait_frames"] = int(carry_hover_wait_rows.sum())
    result["carry_lower_start_source_frame"] = (None if carry_lower_start_row < 0
                                                  else int(frames[carry_lower_start_row]))
    result["carry_path_mode"] = args.carry_path
    result["carry_block_source_frame"] = int(carry_block_source_frame)
    result["carry_block_reason"] = carry_block_reason
    result["carry_path_seam_mm"] = (None if not np.isfinite(carry_path_seam_mm).any()
                                    else float(carry_path_seam_mm[np.flatnonzero(
                                        np.isfinite(carry_path_seam_mm))[0]]))
    result["carry_path_seam_deg"] = (None if not np.isfinite(carry_path_seam_deg).any()
                                     else float(carry_path_seam_deg[np.flatnonzero(
                                         np.isfinite(carry_path_seam_deg))[0]]))
    result["registered_windows"] = [[int(r["first"]), int(r["last"])] for r in registered_windows]
    result["declared_regrasp_windows"] = declared_regrasp_windows
    if args.auto_grasp:
        result["automatic_grasp"] = {"selected": candidate, "proven_by_short_trial": candidate is not None}
    result["loaded_pair_sha256"] = loaded_pair_sha256
    if getattr(args, "refit_passive_wrist", False):
        result["passive_wrist_refit_control_rows"] = passive_wrist_refit_rows
    if preflight_ik_sha256 is not None:
        result["preflight_ik_seed_sha256"] = preflight_ik_sha256
    if execution_seed is not None:
        result["execution_handoff"] = {
            **declared_handoff,
            "input_base_world_se2": seed_base[0].tolist(),
            "initialized_base_world_se2": initial_execution_base.tolist(),
            "stage0_start_body_clearance_mm": 1000 * stage0_start_clearance,
            "used_stage0_start": use_stage0_start,
            "grasp_required_normal_force_per_finger_n": grasp_force_threshold_n,
            "grasp_max_min_finger_force_n": float(grasp_normal_force_n.min(axis=1).max()),
            "input_arm_joints_rad": seed_arm[0].tolist(),
            "initialized_arm_joints_rad": initial_execution_arm.tolist(),
            "startup_execution_ik": startup_ik,
        }
    (out/"verdict.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

