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
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from cb_large_range_sim import _build_scene, bp, lrt, rg
from cycle_gate import PairReleaseAdapter, ReleaseGate
from contact_replay_policy import contact_plan, lead_stations, protected_transport


def asset(package, name):
    path = Path(name)
    return path if path.is_absolute() else package / path


def _pitch_project(q3, env):
    # round8_station_fix (part 2): project raw torso joints onto the pitch-feasible
    # set with torso_pitch_coordinates' own round5 _fallback clipping rule. The
    # encode=False main path maps its input as unit-cube coordinates
    # (angle = low + span*value), so post-processing SOLVED joint values with it
    # re-maps the posture instead of projecting it (round7/8 WARP-chain evidence:
    # frozen-segment pad residual stuck at ~146 mm with fixed_stance_resolve_rows=0).
    p1, p2, p3 = np.broadcast_to(np.asarray(env, float), (3,))
    v = np.array(q3, dtype=float)
    v[0] = np.clip(v[0], -p1, p1)
    v[1] = np.clip(v[1], -p2 - v[0], p2 - v[0])
    v[2] = np.clip(v[2], v[0] + v[1] - p3, v[0] + v[1] + p3)
    return v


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stable-support-frames", type=int, default=3)
    parser.add_argument("--support-fraction", type=float)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed relative to the source frame rate")
    parser.add_argument("--contact-policy", action="store_true",
                        help="Probe actual contacts, then replan the same pair with contact-aware transport")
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
    args = parser.parse_args()
    if args.progressive_motion and not args.contact_policy:
        parser.error("--progressive-motion requires --contact-policy")
    shared = load_shared_config(args.config)
    out = args.output.resolve()
    if args.contact_policy:
        probe_out = out/"contact_probe"
        replay(args, probe_out, shared)
        with np.load(probe_out/"multicontact_trace.npz", allow_pickle=False) as probe:
            replay(args, out, shared, probe)
    else:
        replay(args, out, shared)


def replay(args, out, shared, probe=None):
    package = args.package.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pair_bytes = (package/"paired_targets.npz").read_bytes()
    loaded_pair_sha256 = hashlib.sha256(pair_bytes).hexdigest()
    manifest = package/"agile_pair_manifest.json"
    registered_windows = []
    if manifest.is_file():
        _manifest_data = json.loads(manifest.read_text())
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
    meta = json.loads((package/"geometry.json").read_text())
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
    source_pad = pad
    source_pad_left = pad_left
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

    scene, robot = _build_scene(planar_base=True)
    if not np.isclose(scene.get_timestep(), 1/250):
        raise ValueError("R1 scene must run at 250 Hz")
    material = scene.create_physical_material(1., .9, 0.)
    add_supports(scene, supports, material, float(meta.get("support_height_m", .045)))
    body = add_object(scene, package, object_id, objects[object_id], reference[0], material)

    joints = robot.get_active_joints()
    ji = {joint.get_name(): i for i, joint in enumerate(joints)}
    planar = [ji[name] for name in ("planar_joint_x", "planar_joint_y", "planar_joint_yaw")]
    arm = [ji[f"right_arm_joint{i}"] for i in range(1, 7)]
    torso = [ji[f"torso_joint{i}"] for i in range(1, 5)]
    arm += torso
    fingers = [ji[f"right_gripper_finger_joint{i}"] for i in (1, 2)]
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
        q[left] = rg.R1_LEFT_START
    robot.set_qpos(q)
    limits = np.vstack((bp._limits("right"), [joints[i].get_limits()[0] for i in torso]))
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
    for i, joint in enumerate(joints):
        if i in fingers or (grip_left is not None and secondary is not None and i in left_fingers):
            joint.set_drive_property(stiffness=4000., damping=120., force_limit=28.)
        elif i in planar:
            joint.set_drive_property(stiffness=35000., damping=3000., force_limit=5000.)
        else:
            joint.set_drive_property(stiffness=2400., damping=150.)

    base_ref = np.asarray(targets["base_reference_se2"], dtype=float) if "base_reference_se2" in targets else None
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
    yaw_convention = str(targets["base_yaw_convention"]) if "base_yaw_convention" in targets else "r1_relative"
    if yaw_convention not in ("world", "r1_relative"):
        raise ValueError("Unknown base yaw convention")
    if yaw_convention == "world":
        base_ref[:, 2] -= initial_yaw
    base_ref[:, :2] -= initial_xy
    base_ref[:, 2] = np.unwrap(base_ref[:, 2])
    station_phase = np.arange(n, dtype=float)
    original_base_ref = base_ref
    if plans:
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
    base_step_max = float(_sk.get("base_step_max_m", .025))
    joint_step_max = float(_sk.get("joint_step_max_deg", 10.))
    yaw_step_max = float(_sk.get("yaw_step_max_deg", 3.))
    seat_kinematics = None                    # scratch 机器人 (站位搜索/落座/固定站位重解共用)
    scratch_arm_idx = None
    _lock_s_f = float(_tr_early.get("acquisition_lock_window_s_before_lifted", .35))
    _span_f = float(_tr_early.get("acquire_freeze_span_s_after_anchor", 2.0))
    if _tr_early.get("freeze_base_reference_in_acquire", True):
        _acq_spans = []
        for _w in (plans[0].source_windows if plans else []):
            _a = int(np.searchsorted(frames, _w["acquired"]))
            _l = int(np.searchsorted(frames, _w.get("lifted", _w["acquired"])))
            _acq_spans.append((max(0, _a - int(round(_lock_s_f * fps))), _a, _l))
        if not _acq_spans:
            for _rec in registered_windows:
                _a = int(np.searchsorted(frames, _rec["anchor_first"]))
                _e = min(int(np.searchsorted(frames, _rec["anchor_first"] + _span_f * fps)), n - 1)
                _acq_spans.append((max(0, _a - int(round(_lock_s_f * fps))), _a, _e))
        # round5 站位筛可行解: 冻结段在参考站位 ±0.30 m / yaw ±15° 网格上, 用包络硬界的
        # 臂 IK 对最难可达行评分, 选 Pad 误差最小的站位 —— 人脚站位对 R1 不必然可达
        # (456 AGILE 抓取位姿在人站位下硬包络内 217 mm 不可达)。
        station_search_errs = []  # round5: 每个抓取尝试段的搜索后最优 max pad 误差 (mm)
        station_injected_spans = []  # round8: 钉到注入站位的抓取尝试段 (冻结段实际基座==注入站位)
        if _acq_spans and _tr_early.get("search_station_in_acquire", True):
            if seat_kinematics is None:
                seat_kinematics = _build_scene()
                _sk_keys = {joint.get_name(): j for j, joint in enumerate(seat_kinematics[1].get_active_joints())}
                scratch_arm_idx = [_sk_keys[joints[j].get_name()] for j in arm]
            _scratch = seat_kinematics[1]
            _env_search = np.radians(np.asarray(pitch_limit, float) - .5 * np.asarray(tracking_margin, float))
            _seed_arm = np.asarray(meta.get("ik_initial_arm_seed_rad", q[arm]), float)
            _seed_arm[6:9] = lrt.torso_pitch_coordinates(_seed_arm[6:9], limits[6:9, 0],
                                                         limits[6:9, 1], _env_search)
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
                            w_pos=42., w_ori=2., target=(target_p[_r], target_R[_r]))
                        # round8_station_fix: correct pitch projection (the encode=False
                        # main path re-maps raw joint values as unit-cube coords)
                        _solved[6:9] = _pitch_project(_solved[6:9], _env_search)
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
    if arm_seed.shape != (len(arm),) or not np.isfinite(arm_seed).all():
        raise ValueError("ik_initial_arm_seed_rad must match the active arm and torso joints")
    # round5: 把初始种子的躯干关节投影进硬 pitch 包络 —— 否则第一帧的步长窗与包络窗
    # 交空, 求解器回退原始限位, 违规逐行传播 (456 round5: 184/300 flex, 实际躯干
    # [17.7/23.8/27.3]° 超硬限位)。arm_seed = [右臂6, 躯干4]; pitch 包络约束前 3 个
    # 躯干关节 (torso_link_pitch = cumsum([q1,q2,-q3]))。
    try:
        _env_seed = np.radians(np.asarray(pitch_limit, float) - np.asarray(tracking_margin, float))
        arm_seed[6:9] = lrt.torso_pitch_coordinates(
            arm_seed[6:9], limits[6:9, 0], limits[6:9, 1], _env_seed)
    except Exception:
        pass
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
        initial_seed=np.r_[0., 0., 0., arm_seed], torso_pitch=np.radians(pitch_limit-tracking_margin),
        optimize_continuity=True, secondary_tgt=secondary, hand_task_scales=priority,
        obstacles=obstacles, w_obs=w_obs, obstacles_follow_base=bool(obstacles is not None),
        # round5: 躯干包络放松改为共享配置项 (round4 行为默认 true 以保旧运行可对照;
        # round5 冻结策略为 false —— 用约定硬限位验实际读回, 不可行时报门槛而不是放松)。
        torso_pitch_relax=bool(_sk.get("torso_pitch_relax", True)),
        relax_pitch_thr_mm=float(
            shared.get("torso", {}).get("relax_pitch_thr_mm", 30.)),
        relax_restarts=int(_sk.get("relax_restarts", 8)),
        # round11 双层连续求解 (第二层, 公共策略): 躯干倾角软代价/摆动惩罚 + 接触窗
        # 底盘持位 + 趋势 warm start + 短窗联合重解。全部由共享配置开关, 默认关闭
        # (基线运行逐位不变); 仅在共享 Stage 2 配置启用时才生效。
        torso_swing_weight=float(_sk.get("torso_swing_weight", 0.)),
        torso_soft_tilt_weight=float(_sk.get("torso_soft_tilt_weight", 0.)),
        w_base_hold=float(_sk.get("w_base_hold", 0.)),
        base_hold_profile=_base_hold, base_range_profile=_base_range,
        trend_start_radius=float(_sk.get("trend_start_radius", 0.)),
        trend_discontinuity_mm=float(_sk.get("trend_discontinuity_mm", 30.)),
        window_replan_mm=float(_sk.get("window_replan_mm", 0.)),
        window_replan_len=int(_sk.get("window_replan_len", 0)),
        window_replan_max=int(_sk.get("window_replan_max", 0)),
        window_replan_score_w=float(_sk.get("window_replan_score_w", 1.)))
    solve_inputs = (robot, "right", arm, limits, base_ref[:,0], base_ref[:,1],
                    list(zip(target_p,target_R)), target_p, bp.se2_pose, bp._gripper_pad_fk)
    base, q_plan, pos_error, ori_error = lrt.solve_wbc_track(*solve_inputs, **solve_options)
    optimized_motion_rows = 0
    if plans and args.progressive_motion and plans[0].source_windows:
        more_base, more_q, _, _ = lrt.solve_wbc_track(*solve_inputs, **solve_options,
                                                   progressive_body_motion=True)
        original = np.column_stack([base, q_plan])
        proposal = np.column_stack([more_base, more_q])
        steps = np.r_[base_step_max/np.sqrt(2), base_step_max/np.sqrt(2), np.radians(yaw_step_max),
                      np.full(len(arm), np.radians(joint_step_max))]
        joined = protected_transport(frames, plans, fps, original, proposal, steps)
        constrained = np.abs(lrt.torso_link_pitch(joined[:,9:12])) <= np.radians(pitch_limit-tracking_margin)+1e-8
        in_limits = np.all(joined[:,3:] >= limits[:,0]-1e-8) and np.all(joined[:,3:] <= limits[:,1]+1e-8)
        if np.all(constrained) and in_limits:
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
        torso_pitch=None if pitch_limit is None else np.radians(pitch_limit - tracking_margin),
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
    q[planar] = base[0] + base_offset
    q[arm], q[fingers] = q_plan[0], grip[0]
    if grip_left is not None and left_valid[0]:
        for j, value in zip(left_fingers, grip_left[0]):
            q[j] = np.clip(value, *joints[j].get_limits()[0])
    robot.set_qpos(q)
    for joint, value in zip(joints, q):
        joint.set_drive_target(float(value))

    steps = np.diff(np.floor(np.arange(n+1)*250/playback_fps).astype(int))
    gate = PairReleaseAdapter(targets, args.stable_support_frames)
    actual_object = np.empty((n, 4, 4))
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
    q_actual = np.empty((n, len(joints)))
    commanded_width = float(np.max(grip[0]))
    finger_links = {f"right_gripper_finger_link{i}" for i in (1, 2)}
    left_finger_links = {f"left_gripper_finger_link{i}" for i in (1, 2)}
    left_gates = {}
    left_holding = False
    left_contact_steps = 0
    right_holding = False
    right_contact_steps = 0
    left_command = q[left_fingers].copy()
    left_open_reference = None
    robot_links = {link.entity.get_name() for link in robot.get_links()}
    withdrawal_seen = False
    open_reference = None
    pad_link = robot.find_link_by_name("right_gripper_link")
    issued_base = np.empty_like(base)
    issued_arm = np.empty_like(q_plan)
    issued_pad = pad.copy()
    seat_wait = np.zeros(n, bool)
    placement_request = np.full(n,-1,int)
    if plans:
        for window in plans[0].source_windows:
            event = window["release_intent"]
            if event is None:
                continue
            k = int(np.searchsorted(frames, event))
            ahead = max(1, round(.6*playback_fps))
            if support_ids[k] and not np.any(probe["withdrawal_clear"][k:min(n,k+2*ahead)]):
                placement_request[max(1,k-ahead):k+1] = k
    seat_hold_support = None
    used_seat_hold = False
    used_transport_rejoin = False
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
    _verify_needed = shared.get("verification", {}) if isinstance(shared, dict) else {}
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
    if not np.any(acquire_lock) and registered_windows:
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
    first_lock_k = int(np.flatnonzero(acquire_lock)[0]) if np.any(acquire_lock) else n
    seg_confirmed = False                    # 当前搬运段内已物理确认持物+离台
    seg_confirmed_latch = False              # round5: 本轮是否曾物理确认离台 (硬门槛证据)
    # round11 物理证据阶段门控 (task 6, 公共策略): 载物搬运需 (a) 双指持续持物 +
    # (b) 原支撑卸载 + (c) 物体碰撞几何相对原支撑净空 >= lift_clearance_mm 才放行。
    # 净空用物体网格 z 半高 (与 grasp_alignment 的对象中心偏移同一几何来源) 相对
    # 支撑碰撞几何顶面估算。默认关闭 (0) 保持基线逐位不变。
    _gates_cfg = shared.get("physics_gates", {}) if isinstance(shared, dict) else {}
    _lift_clearance_mm = float(_gates_cfg.get("lift_clearance_mm", 0.))   # 0=off (baseline)
    _lift_hold_mm = float(_gates_cfg.get("lift_hold_mm", 0.))             # 抬升门控下的保持净空 (456 40mm)
    _obj_half_z = None
    _support_top_z = {}
    if _lift_clearance_mm > 0. or _lift_hold_mm > 0.:
        try:
            import trimesh
            for _od in objects.values():
                _mesh_path = asset(package, _od.get("collision_mesh", _od["mesh"]))
                if Path(_mesh_path).is_file():
                    _m = trimesh.load(str(_mesh_path))
                    _obj_half_z = float(np.max(np.abs(_m.bounds), axis=0)[2])
                    break
        except Exception:
            _obj_half_z = None
        if _obj_half_z is None:
            # 几何兜底: 用支撑半高作为对象半高的一半 (保守, 只用于共享策略注释).
            _obj_half_z = float(meta.get("support_height_m", .045)) / 2.
        _sup_h = float(meta.get("support_height_m", .045))
        for _name, _sd in supports.items():
            if "collision_mesh" in _sd:
                # 有碰撞网格的支撑 (非 box): 顶面近似 = 中心 z + 网格 z 半高
                _z_half = float(meta.get("support_height_m", .045)) / 2.
                _support_top_z[_name] = float(_sd["center"][2]) + _z_half
            else:
                _support_top_z[_name] = float(_sd["center"][2]) + _sup_h / 2.
    # 物体碰撞几何底面相对各支撑顶面的净空 (mm), 运行中按每帧实测 actual_object 更新.
    _obj_clearance_mm = np.full(n, np.inf)
    # 原支撑 (第一个非空 support_id) 及其顶面 —— 50mm/40mm 净空门控的固定参考系.
    _orig_sup = next((str(s) for s in support_ids if str(s)), None)
    _orig_sup_top = _support_top_z.get(_orig_sup) if (
        _orig_sup is not None and _support_top_z) else None
    # round5 分支 transplant 状态: 锁窗内暖启动臂陷分支时, 用几何种子解全新分支作目标
    branch_target = None
    branch_target_row = None
    branch_transplants = 0
    branch_walk_rows = 0
    _geometry_seed = np.asarray(meta.get("ik_initial_arm_seed_rad", q[arm]), float).copy()
    # round8_station_fix: correct pitch projection on the transplant seed
    _geometry_seed[6:9] = _pitch_project(
        _geometry_seed[6:9], np.radians(np.asarray(pitch_limit, float) - np.asarray(tracking_margin, float)))
    prev_acquire_lock = False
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
    for i, substeps in enumerate(steps):
        support = support_ids[i]
        finger_contacts = set()
        frame_load = {name: 0. for name in supports}
        previous_base = issued_base[i-1] if i else base[i]
        previous_arm = issued_arm[i-1] if i else q_plan[i]
        # round5 共享执行进度: 运输钉住判定前移到闭爪门控之前, 让"底盘到位"对准
        # 被钉住的站位而不是仍在移动的计划行。钉住条件 = 在已注册/物理抓取锁窗内
        # (接近+闭爪+抬升尝试), 或物理持物但尚未确认离台 —— 短暂触碰不放行搬运
        # (456 反例门)。确认离台 (双指持稳 + 支撑承载连续低于 detach 门槛) 后底盘
        # 按计划搬运; 释放或新窗起点重新武装。不再有 <=5mm 的计划步进泄漏。
        if acquire_lock[i] and not prev_acquire_lock:
            seg_confirmed = False            # 新抓取窗起点: 重新武装运输门控
        _threshold_prev = 0.0 if not i else support_fraction*mass*9.81*int(steps[i-1])/250
        _bilateral_prev = bool(i and bilateral_substeps[i-1] >= max(1, int(np.ceil(_hold_min/2.))))
        # 空支撑位 (support='', 物体悬空/站间) 无支撑承载证据, 不构成离台判据。
        _empty_support = not support or not support_ids[i-1]
        _detach_prev = (bool(_bilateral_prev)
                        and i
                        and not _empty_support
                        and support == support_ids[i-1]
                        and support_impulse[support][i-1] < _detach_frac*_threshold_prev)
        _detach_run = (_detach_run + 1) if _detach_prev else 0
        # round11 物理证据阶段门控: 载物搬运除 (b) 支撑卸载外, 还需 (c) 物体碰撞几何
        # 相对**原支撑**顶面净空 >= lift_clearance_mm (默认 50mm; =0 关闭保持基线)。
        # 净空用上一帧实测物体 z (本帧测量发生在闭爪/搬运门控之后, 用上帧近似)。
        _clearance_ok = True
        if (_lift_clearance_mm > 0. and _orig_sup_top is not None
                and _obj_half_z is not None):
            _clr = (_obj_clearance_mm[i] if _obj_clearance_mm[i] < np.inf else _obj_clearance_mm[i-1]
                    if i and _obj_clearance_mm[i-1] < np.inf else 0.0)
            _clearance_ok = bool(_clr >= _lift_clearance_mm)
        # 40mm 净空禁止搬运: 即便原支撑已卸载 (短暂 detach), 只要物体底面仍低于
        # lift_hold_mm (=40mm), 载物搬运就不得放行 (F102-104 反例门)。
        _hold_ok = True
        if (_lift_hold_mm > 0. and _orig_sup_top is not None and _obj_half_z is not None):
            _clr2 = (_obj_clearance_mm[i] if _obj_clearance_mm[i] < np.inf else _obj_clearance_mm[i-1]
                     if i and _obj_clearance_mm[i-1] < np.inf else 0.0)
            if _clr2 < _lift_hold_mm:
                seg_confirmed = False            # 物体未真正离台 -> 钉住
        _lifted_confirmed = bool(_detach_run >= int(_verify_needed.get("stable_support_frames", 3))
                                 and _clearance_ok)
        if _lifted_confirmed:
            seg_confirmed = True
            seg_confirmed_latch = True
        transport_lock[i] = bool(acquire_lock[i]) or (bool(right_holding) and not seg_confirmed)
        _plan_step = float(np.linalg.norm(base[i, :2]-previous_base[:2])) if i else 0.0
        if transport_lock[i] and _plan_step > _premature_mm/1000.:
            premature_transport[i] = True
        if seg_confirmed and _plan_step > 1e-9:
            transport_confirmed[i] = True
        transport_authorized[i] = not transport_lock[i]
        prev_acquire_lock = bool(acquire_lock[i])
        # task 2 / Stage 2 门控: 底盘实际到站且几乎静止, 才允许本轮向"更闭"的方向
        # 移动夹爪 (闭爪/下放前必须先到位并停下)。到位容差 = 2×允许帧步长; 静止 =
        # 最近 ~0.1s 底盘实际欧氏步长 < 1/2 允许步长。用 base[i] (计划目标) 而非
        # issued_base[i] (本轮才写入) 比较实际到位; 钉住行对准被钉住的站位。
        _base_step_half = base_step_max/np.sqrt(2.)
        _base_act = (q_actual[i-1, planar]-base_offset if i else base[0])
        _stat_ref = previous_base if transport_lock[i] else base[i]
        _base_stat = float(np.linalg.norm(_stat_ref[:2]-_base_act[:2])) if i else 0.0
        _still = True
        if i:
            _k0 = max(0, i-int(round(.1*playback_fps)))
            _steps_t = float(np.linalg.norm(base[i, :2]-base[_k0, :2]))
            _still = _steps_t <= .5*_base_step_half
        # task 2 (shared Stage 2): "底盘到位并停稳"以**位置到位**为闸 (到位容差
        # 2×帧步长上限)。registered 锁窗会让底盘在锚定段内持续做微小校正 (计划目标
        # 每帧微进), 严格 _still (最近 0.1s 运动 < 半帧步长) 在整个窗内为 False,
        # 连锁 _close_blocked -> 夹爪被强制保持在张开位 (round-2 456: 接近物体时
        # executed_grip 仍 45mm 打开, 0 接触)。到位后允许闭爪与下放是任务 2 的意图:
        # "到位并停稳" 指已到达目标位姿, 而不是在赶路途中闭爪。_still 仍用于
        # base_delayed 诊断与 base_settled 记录, 但不阻断闭爪。
        base_arrived = bool(_base_stat <= 2*_base_step_half)
        base_settled[i] = bool(base_arrived and _still)
        if i and base_settled[i-1] and not base_settled[i]:
            base_delayed[i] = True
        # 底盘未到位 (未到达目标位姿) 才按住闭爪/下放; 已到位 (含锁窗内微小校正)
        # 允许闭爪。夹爪在未到位时只能保持现状或先张开。
        _close_blocked = not base_arrived
        desired_width = float(plans[0].aperture[i] if plans else np.max(grip[i]))
        # round5: 机械最小开口下限 —— 闭到 0 会让同夹爪两指连杆互压 (ep4 r6 自碰 61 帧)。
        # 只抬底, 不改任何开/闭意图的相对关系 (opening 判断在 floor 之后仍一致)。
        if _min_width > 0.:
            desired_width = max(desired_width, _min_width)
        opening = desired_width > commanded_width
        if _close_blocked and not opening:
            desired_width = commanded_width      # 未到位时不允许进一步闭合
        current_auth = bool(i and authorized[i-1] and support == support_ids[i-1])
        if i and (support != seat_hold_support or desired_width < commanded_width):
            seat_hold_support = None
        if plans and i and right_holding and not current_auth and support and support == support_ids[i-1]:
            loaded = held_support_impulse[i-1] >= support_fraction*mass*9.81*steps[i-1]/250
            if loaded:
                k = placement_request[i]
                released_pose = reference[k] if k >= 0 else reference[i]
                angular = released_pose[:3,2] @ actual_object[i-1,:3,2]
                nearby = np.linalg.norm(released_pose[:2,3]-actual_object[i-1,:2,3]) <= .04
                samples = slice(max(0,i-2), i)
                stable = i >= 2 and np.all(support_ids[samples] == support) and np.all(
                    held_support_impulse[samples] >= support_fraction*mass*9.81*steps[samples]/250)
                supported_seat = (stable and k >= 0 and support == support_ids[k]
                                  and nearby and angular >= np.cos(np.deg2rad(8.)))
                would_leave = opening and (np.linalg.norm(pad[i,:3,3]-pad[i-1,:3,3]) > .004
                                          or np.linalg.norm(pad[i,:3,:3]-pad[i-1,:3,:3]) > .04)
                if supported_seat or would_leave:
                    seat_hold_support = support
        seat_wait[i] = seat_hold_support is not None
        if seat_wait[i]:
            issued_pad[i] = issued_pad[i-1]
        base_target = previous_base if (seat_wait[i] or transport_lock[i]) else base[i]
        # round5 共享执行进度: 底盘钉住时腕部不再取 q_plan[i] (它按会移动的计划底盘
        # 解出, 钉住后腕部世界目标失控 —— r6 456 F71-242 命令对实测 P95 ~1009 mm),
        # 而是以上一帧实际解为种子, 在钉住的站位上把臂重解到当前 pad 目标: 固定站位
        # 完成接近/闭爪/抬升 (复核: "等待时应给仍可执行的固定站位抓取/抬升目标")。
        # 每帧步进受 joint_step_max 限制, 解出且躯干包络内、不比上一帧更差才采纳。
        if seat_wait[i]:
            arm_target = previous_arm
        elif transport_lock[i]:
            if seat_kinematics is None:
                seat_kinematics = _build_scene()
                scratch_keys = {joint.get_name(): j for j, joint in enumerate(seat_kinematics[1].get_active_joints())}
                scratch_arm_idx = [scratch_keys[joints[j].get_name()] for j in arm]
            scratch = seat_kinematics[1]
            scratch_q = scratch.get_qpos()
            # round5: 躯干包络作为硬界参与重解 —— 种子先投影回包络 (计划超包络时
            # 逐步拉回, 幅度 < joint_step_max), 求解上下界与包络相交; 采纳判据改为
            # "不比上一帧更差" (旧 within_pitch 拒绝会把已经超包络的种子永远冻结)。
            _env = np.radians(np.asarray(pitch_limit) - .5*np.asarray(tracking_margin))
            _seed = previous_arm.copy()
            _seed[6:9] = np.clip(_seed[6:9], -_env, _env)
            scratch_q[scratch_arm_idx] = _seed
            scratch.set_root_pose(bp.se2_pose(*base_target))
            scratch.set_qpos(scratch_q)
            count = 10  # 右臂 6 关节 + 躯干 4 关节 (limits[:10] 与 arm[:10] 对齐)
            lo = np.maximum(limits[:count, 0], _seed[:count] - np.deg2rad(joint_step_max))
            hi = np.minimum(limits[:count, 1], _seed[:count] + np.deg2rad(joint_step_max))
            # 实际关节可微超限位 (PD 过冲) —— 种子在限位外时步长窗可能反转, 收敛到限位内。
            _bad = lo > hi
            if _bad.any():
                _mid = np.clip(_seed[:count][_bad], limits[:count, 0][_bad], limits[:count, 1][_bad])
                lo[_bad] = _mid - 5e-4
                hi[_bad] = _mid + 5e-4
            solved = bp.limit_aware_resolve(scratch, "right", scratch_arm_idx[:count],
                                            _seed[:count], lo, hi,
                                            w_pos=42., w_ori=2., target=(target_p[i], target_R[i]))
            # pitch 包络约束的是累计 pitch (cumsum), 不是单关节 —— 解出的躯干投影回
            # 包络 (否则三关节各 15° 叠出 45° pitch)。
            # round8_station_fix: correct pitch projection (see _pitch_project)
            solved[6:9] = _pitch_project(solved[6:9], _env)
            new_p, new_r = bp._gripper_pad_fk(scratch, "right", scratch_arm_idx[:count], solved)
            old_p, _old_r = bp._gripper_pad_fk(scratch, "right", scratch_arm_idx[:count], _seed[:count])
            # round5 分支 transplant: 暖启动臂可能陷在够不到抓取位的 IK 分支 (±10°/帧
            # 窗内无论权重都无法改善 —— 456 实测 100mm 卡死)。用几何种子解一次全新
            # 分支作"分支目标", 臂按每帧 ≤joint_step_max 直线走过去 (走位期允许 pad
            # 误差暂时变大), 到达后回到常规有界微跟踪。
            _fresh_needed = (branch_target is None
                             or branch_target_row is None
                             or np.linalg.norm(target_p[i] - target_p[branch_target_row]) > .005)
            _seed_err = float(np.linalg.norm(old_p - target_p[i]))
            if _fresh_needed and _seed_err > .02:
                _fq = robot.get_qpos()
                _fq[scratch_arm_idx] = _geometry_seed[:count]
                scratch_q[scratch_arm_idx] = _geometry_seed[:count]
                scratch.set_qpos(scratch_q)
                _flo = limits[:count, 0].copy()
                _fhi = limits[:count, 1].copy()
                _fsolved = bp.limit_aware_resolve(scratch, "right", scratch_arm_idx[:count],
                                                  _geometry_seed[:count], _flo, _fhi,
                                                  w_pos=42., w_ori=2., target=(target_p[i], target_R[i]))
                # round8_station_fix: correct pitch projection (see _pitch_project)
                _fsolved[6:9] = _pitch_project(_fsolved[6:9], _env)
                _fp, _fR = bp._gripper_pad_fk(scratch, "right", scratch_arm_idx[:count], _fsolved)
                if float(np.linalg.norm(_fp - target_p[i])) < _seed_err - .005:
                    branch_target = previous_arm.copy()
                    branch_target[:count] = _fsolved
                    branch_target_row = i
                    branch_transplants += 1
            if branch_target is not None:
                _d = branch_target[:count] - previous_arm[:count]
                if float(np.max(np.abs(_d))) <= np.deg2rad(joint_step_max):
                    branch_target = None  # 已走到分支目标, 回到常规微跟踪
                    branch_target_row = None
                else:
                    _step = np.deg2rad(joint_step_max)
                    arm_target = previous_arm.copy()
                    arm_target[:count] = previous_arm[:count] + np.clip(_d, -_step, _step)
                    # 走位路径的躯干逐帧投影回包络 (关节空间直线会穿过超包络构型)
                    # round8_station_fix: correct pitch projection (see _pitch_project)
                    arm_target[6:9] = _pitch_project(arm_target[6:9], _env)
                    branch_walk_rows += 1
            if branch_target is None:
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
                    if np.linalg.norm(new_p-target_p[i]) <= np.linalg.norm(old_p-target_p[i]):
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
        if (seat_wait[i] and not current_auth and right_holding and seat_descent < .008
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
            target_p = old_p - [0., 0., dz]
            lo = np.maximum(limits[:count,0], seed-np.deg2rad(2.))
            hi = np.minimum(limits[:count,1], seed+np.deg2rad(2.))
            solved = bp.limit_aware_resolve(scratch, "right", indices, seed,
                                           lo, hi, w_pos=42., w_ori=10.,
                                           target=(target_p, old_r))
            new_p, new_r = bp._gripper_pad_fk(scratch, "right", indices, solved)
            within_pitch = count == 6 or np.all(np.abs(lrt.torso_link_pitch(solved[6:9]))
                                               <= np.radians(pitch_limit-.5*tracking_margin))
            if within_pitch and new_p[2] < old_p[2] and np.linalg.norm(new_p-target_p) < .0003:
                arm_target = previous_arm.copy()
                arm_target[:count] = solved
                issued_pad[i,:3,3] = new_p
                issued_pad[i,:3,:3] = new_r
                seat_descent += old_p[2]-new_p[2]
        seat_descent_mm[i] = seat_descent*1000
        delta = base_target-previous_base
        delta_arm = arm_target-previous_arm
        # round11 交互局部降速: 慢速窗内把命令步长上限乘 slow_factor_rows[i] (只缩
        # 不伸), 让接近/闭爪/抬升/下放各段在真实时间里多走几步, 减小 cmd->measured
        # 偏差; 窗外因子=1 原样。该因子作用到"命令步长上限", 不等同于修改门控。
        _step_slow = slow_factor_rows[i] if _slow_on else 1.
        # round5: 运输锁解锁后的回接也必须逐步 —— 钉住期间计划继续前行, 直接取
        # q_plan[i]/base[i] 会让底盘/腕部瞬移。与 seat_hold 同待遇: 第一次锁过后
        # (sticky), 之后每帧都从上一帧下发值按物理步长上限回接, 计划一致的行裁剪
        # 是空操作 (计划本身受同样步长约束)。
        used_transport_rejoin |= transport_lock[i]
        if used_seat_hold or used_transport_rejoin:
            # Rejoin from the last issued seat pose without skipping a joint
            # or base step when the source clock has already moved ahead.
            bound = np.r_[base_step_max/np.sqrt(2), base_step_max/np.sqrt(2), np.deg2rad(yaw_step_max)]
            bound[:3] *= _step_slow
            delta = np.clip(delta, -bound, bound)
            delta_arm = np.clip(delta_arm, -np.deg2rad(joint_step_max)*_step_slow,
                                np.deg2rad(joint_step_max)*_step_slow)
        used_seat_hold |= seat_wait[i]
        # task 2 (shared Stage 2) 运输门控: 锁窗内 issued_base 保持上帧实际值, 不得
        # 按计划平移 (与 seat_wait 同等待遇)。即便后续不再 seat_hold, 也不跳过锁帧。
        issued_base[i] = previous_base + delta if (used_seat_hold or transport_lock[i] or used_transport_rejoin) else base[i]
        # round8_station_fix (part 5b): free rows ALSO keep per-frame joint continuity.
        # The WBC solver can emit q_plan steps > joint_step_max on the approach turn
        # (acceptance measured 47.6 deg @F48, 45.8 @F52); issuing them raw was the
        # runtime continuity violation.  Free rows step toward the plan within
        # joint_step_max per frame like seat/rejoin rows do; contact/hold rows are
        # unaffected.  No gate value changed.
        if used_seat_hold or transport_lock[i] or used_transport_rejoin:
            issued_arm[i] = previous_arm + delta_arm
        else:
            _dmax = np.deg2rad(joint_step_max)*_step_slow
            _d = np.clip(q_plan[i]-previous_arm, -_dmax, _dmax)
            issued_arm[i] = previous_arm + _d
        # R9 FIX (round9): the hard gate is on the FINAL DISPATCH (arm_joint_targets =
        # issued_arm).  Baseline dispatches torso pitch up to 22.7 deg (first exceed F9)
        # from solve_wbc_track's torso branch flips (q3 -23<->+24, up to 47 deg/frame).
        # Clamp the post-hold REJOIN rows' dispatched torso onto the hard envelope [12,
        # 16,18] and drive physics to that same clamped value (dispatch == drive).  The
        # approach/acquire/hold rows stay byte-identical to baseline (they bring the pad
        # to the object; measurements show clamping them breaks the grasp).  No gate
        # value changes and no control weights touched.
        if used_transport_rejoin and not acquire_lock[i]:
            issued_arm[i, 6:9] = _pitch_project(
                issued_arm[i, 6:9], np.radians(np.asarray(pitch_limit, float)))
        _issued_step = issued_arm[i] - previous_arm
        if right_holding and opening and not current_auth:
            desired_width = commanded_width
        # task 3 (shared Stage 2): 运输期保持闭爪 —— right_holding 期间即使源目标
        # 有开大意图也不松开 (contact_plan 已用 latched aperture 钳制; 这里兜底防
        # 任何 planner/来源开大一帧)。 放稳段仍由 authorized + load 门控决定开爪。
        if right_holding:
            desired_width = min(desired_width, commanded_width)
        if current_auth and desired_width > commanded_width and open_reference is None:
            open_reference = q_actual[i-1, fingers].copy()
        left_load = 0.
        left_clear_steps = 0
        left_asked = float(np.max(grip_left[i])) if grip_left is not None and left_valid[i] else float(np.max(left_command))
        left_current_auth = bool(i and authorized_left[i-1] and support == support_ids[i-1])
        left_gate = left_gates.setdefault(support, ReleaseGate(args.stable_support_frames)) if support and grip_left is not None else None
        if grip_left is not None and left_valid[i]:
            desired_left = grip_left[i]
            if len(plans) > 1 and plans[1].holder[i]:
                desired_left = np.minimum(desired_left, plans[1].aperture[i])
                left_asked = float(np.max(desired_left))
            if left_holding and left_asked > max(left_command) and not left_current_auth:
                desired_left = left_command
            if left_current_auth and left_asked > max(left_command) and left_open_reference is None:
                left_open_reference = q_actual[i-1, left_fingers].copy()
            for j, value in zip(left_fingers, desired_left):
                bounds = joints[j].get_limits()[0]
                joints[j].set_drive_target(float(np.clip(value, *bounds)))
            left_command = np.asarray(desired_left).copy()
        for j in fingers:
            joints[j].set_drive_target(desired_width)
        executed_grip[i] = desired_width
        for sub in range(int(substeps)):
            u = (sub+1)/substeps
            # round5: 臂关节速度前馈 —— planar 关节一直有 set_drive_velocity_target,
            # 臂关节没有, 快段实测落后命令 P95 ~30° (r6 四层误差 L3→L4 的主因)。
            # 与 planar 同一处理: 线性插值位置目标 + 帧内恒速前馈。
            # R9 FIX: rejoin rows are driven to the clamped dispatch (dispatch == drive);
            # approach/acquire/hold rows keep the baseline drive byte-identically.
            # round11 交互局部降速: 慢速窗内 drive 的帧内增量也乘 _step_slow, 让物理
            # 在真实时间里真正慢下来 (位置目标仍到原目标, 只是每步走得更小)。
            if used_transport_rejoin and not acquire_lock[i]:
                _dstep = _issued_step * _step_slow
                _drv = (previous_arm + _issued_step*u).copy()
            else:
                _dstep = delta_arm * _step_slow
                _drv = (previous_arm + _dstep*u).copy()
            for j, value, velocity in zip(arm, _drv,
                                          (_dstep*250/substeps if substeps else _dstep*250)):
                joints[j].set_drive_target(float(value))
                joints[j].set_drive_velocity_target(float(velocity))
            for j, value, velocity in zip(planar,
                                          previous_base+(delta*_step_slow)*u+base_offset,
                                          (delta*_step_slow)*250/substeps):
                joints[j].set_drive_target(float(value))
                joints[j].set_drive_velocity_target(float(velocity))
            rg.step_sim(scene, robot)
            sub_fingers = set()
            sub_left = set()
            sub_load = 0.
            robot_hit_support = False
            hit_links = set()
            self_contact_pairs = set()
            ground_hit = False
            has_other_object_contact = False
            for contact in scene.get_contacts():
                a, b = (body.get_entity().get_name() for body in contact.bodies)
                if sum(float(np.linalg.norm(point.impulse)) for point in contact.points) <= 1e-6:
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
                ground_hit |= other == "ground"
                if other in supports:
                    vertical = sum(abs(float(point.impulse[2])) for point in contact.points
                                   if abs(float(point.normal[2])) > .8)
                    frame_load[other] += vertical
                    if other == support:
                        sub_load += vertical
                if other in finger_links:
                    sub_fingers.add(other)
                elif other in left_finger_links:
                    sub_left.add(other)
                elif other != support:
                    has_other_object_contact = True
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
            support_collision_substeps[i] += int(robot_hit_support)
            if robot_hit_support:
                support_collision_links[i] |= hit_links
            if self_contact_pairs:
                self_collision_substeps[i] += 1
                self_collision_links[i] |= self_contact_pairs
        bilateral = bilateral_substeps[i] > 0
        if bilateral_substeps[i] >= np.ceil(.6*substeps):
            right_contact_steps += substeps
            right_holding |= right_contact_steps >= 12
        else:
            right_contact_steps = 0
        for name in supports:
            support_impulse[name][i] = frame_load[name]
        actual_object[i] = body.get_pose().to_transformation_matrix()
        # round11 阶段门控: 更新本帧物体碰撞几何相对**原支撑**顶面的净空 (供下一帧
        # 搬运门控). 固定用原支撑 (第一个非空 support), 与 negative_checks 一致.

        if _orig_sup_top is not None and _obj_half_z is not None:
            _obj_clearance_mm[i] = (actual_object[i][2, 3] - _obj_half_z - _orig_sup_top) * 1000.
        else:
            _obj_clearance_mm[i] = float('inf')
        actual_pad[i] = pad_link.entity.get_pose().to_transformation_matrix()
        actual_pad[i, :3, 3] += actual_pad[i, :3, 0] * rg.PAD_FWD
        if actual_pad_left is not None:
            actual_pad_left[i] = left_link.entity.get_pose().to_transformation_matrix()
            actual_pad_left[i, :3, 3] += actual_pad_left[i, :3, 0] * rg.PAD_FWD
        q_actual[i] = robot.get_qpos()
        measured_opening[i] = open_reference is not None and np.all(q_actual[i,fingers] > open_reference + .001)
        key = (object_id, support)
        threshold = support_fraction*mass*9.81*int(substeps)/250
        withdrawal_clear = bool(current_auth and measured_opening[i] and not finger_contacts
                                and frame_load.get(support, 0.) >= threshold
                                and support_only_substeps[i] == substeps)
        withdrawal[i] = withdrawal_clear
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
                                                  left_load, threshold, bilateral_left[i] > 0, left_clear)
            if left_clear:
                left_holding = False
                left_open_reference = None
        thresholds = {key: threshold}
        loads = {key: held_support_impulse[i] if support_collision_substeps[i] == 0 else 0.}
        bilateral_map = {key: bilateral and right_holding}
        auth = gate.update(i, loads, thresholds, bilateral_map, withdrawal_clear)
        authorized[i] = auth
        if withdrawal_clear:
            seat_hold_support = None
            right_holding = False
            withdrawal_seen = True
            open_reference = None
            seg_confirmed = False            # 释放后: 下一次抓取重新武装运输门控
        elif withdrawal_seen and bilateral and not opening:
            regrasp_contact[i] = True
            withdrawal_seen = False
        commanded_width = desired_width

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
    for event in events:
        wd = np.flatnonzero(withdrawal[event+1:])
        if not len(wd):
            continue
        start = event + 1 + int(wd[0])
        window_end = start + int(max(1, round(1.0*playback_fps)))
        if window_end > n:
            window_end = n
        if window_end - start < max(1, round(.5*playback_fps)):
            continue
        pose_span = np.linalg.norm(np.ptp(actual_object[start:window_end, :3, 3], axis=0))
        supported = np.array([support_only_substeps[k] > 0 for k in range(start, window_end)])
        no_collide = np.all(support_collision_substeps[start:window_end] == 0)
        no_regrasp = not np.any(regrasp_contact[start:window_end])
        rest_rows.append(dict(release_source_frame=int(frames[event]),
                              settle_start_source_frame=int(frames[start]),
                              settle_source_seconds=float((window_end-start)/playback_fps),
                              position_span_mm=float(pose_span*1000),
                              support_only_all=bool(np.all(supported)),
                              no_robot_collision=bool(no_collide),
                              no_regrasp=bool(no_regrasp),
                              rested=bool(pose_span <= 0.005 and np.all(supported) and no_collide and no_regrasp)))
    # round5 硬门槛 (add-only): 按实际读回验约定硬限位, 不可行时如实报门槛。
    _actual_torso_deg = np.degrees(np.abs(lrt.torso_link_pitch(q_actual[:, torso[:3]])))
    _torso_max = _actual_torso_deg.max(axis=0)
    _arm_actual = q_actual[:, arm]
    _margin_deg = np.minimum(_arm_actual - limits[:, 0], limits[:, 1] - _arm_actual).min(0) * 180. / np.pi
    _finger_pair = {frozenset(("right_gripper_finger_link1", "right_gripper_finger_link2")),
                    frozenset(("left_gripper_finger_link1", "left_gripper_finger_link2"))}
    _gate_self_frames = [int(i) for i in range(n)
                         if any(frozenset(pair) not in _finger_pair for pair in self_collision_links[i])]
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
        lift_confirmed=bool(seg_confirmed_latch),
        transport_confirmed_rows=int(transport_confirmed.sum()),
        premature_transport_rows=int(premature_transport.sum()),
        release_events=int(len(events)),
        release_required_load_bearing=True,
        settle_rest_verified=int(sum(1 for r in rest_rows if r["rested"])),
    )
    actual_pair = np.linalg.inv(actual_pad) @ actual_object
    target_pair = np.linalg.inv(pad) @ reference
    pair_error = np.linalg.norm(actual_pair[:, :3, 3]-target_pair[:, :3, 3], axis=1)
    auxiliary = {} if actual_pad_left is None else dict(
        actual_pad_left=actual_pad_left, target_pad_left=pad_left, left_pad_valid=left_valid,
        source_pad_left=source_pad_left)
    policy_fields = dict(source_pad=source_pad, commanded_pad=issued_pad, hand_task_scales=priority,
                         bilateral_substeps_left=bilateral_left, ground_contact_substeps=ground_contact,
                         authorized_release_left=authorized_left,
                         measured_opening_left=measured_opening_left, base_reference_station_phase=station_phase,
                         seat_hold_rows=seat_wait, seat_descent_mm=seat_descent_mm,
                         acquire_lock_rows=acquire_lock, transport_lock_rows=transport_lock,
                         premature_transport_rows=premature_transport,
                         transport_authorized_rows=transport_authorized,
                         self_collision_substeps=self_collision_substeps)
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
    np.savez_compressed(out/"multicontact_trace.npz",
        loaded_pair_sha256=loaded_pair_sha256,
        base_world_se2=q_actual[:, planar], base_world_se2_target=issued_base+base_offset,
        source_frames=frames, source_time_frames=frames.astype(float), physics_substeps=steps, source_fps=fps, playback_fps=playback_fps,
        sim_time_s=np.cumsum(steps)/250, actual_object=actual_object,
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
        base_settled=base_settled, base_arrival_delayed_frames=base_delayed,
        released_rest_records=np.array(rest_rows, dtype=object),
        transport_confirmed_rows=transport_confirmed,
        fixed_stance_resolve_rows=fixed_stance_resolved,
        command_pad_fk=command_pad_fk,
        interaction_slow_windows=np.array(_slow_windows, dtype=object) if _slow_windows else None,
        interaction_slow_factor_rows=slow_factor_rows if _slow_on else None,
        object_clearance_mm=_obj_clearance_mm,
        **auxiliary, **policy_fields)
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
        release_event_source_frames=frames[events].tolist(),
        regrasp_cycles=regrasp_cycles,
        bilateral_contact_frames=int((bilateral_substeps > 0).sum()),
        held_support_frames=int((held_support_impulse > 0).sum()),
        measured_open_source_frames=frames[np.flatnonzero(measured_opening & ~np.r_[False, measured_opening[:-1]])].tolist(),
        withdrawal_clear_source_frames=frames[np.flatnonzero(withdrawal)].tolist(),
        robot_support_collision_frames=int((support_collision_substeps > 0).sum()),
        robot_support_collision_links=link_summary,
        robot_self_collision_frames=int((self_collision_substeps > 0).sum()),
        robot_self_collision_links=self_link_summary,
        base_settled_frames=int(base_settled.sum()),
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
    result["transport_lock_frames"] = int(transport_lock.sum())
    result["transport_lock_source_frames"] = frames[np.flatnonzero(transport_lock)].tolist()
    result["premature_transport_frames"] = int(premature_transport.sum())
    result["premature_transport_source_frames"] = frames[np.flatnonzero(premature_transport)].tolist()
    result["transport_authorized_frames"] = int(transport_authorized.sum())
    result["transport_lock_source"] = lock_source
    # round5: 四层误差 (目标→IK→下发→实测) 与硬门槛块 (add-only)。
    result["execution_layers"] = _layers
    result["hard_gates"] = hard_gates
    result["fixed_stance_resolve_rows"] = int(fixed_stance_resolved.sum())
    result["transport_confirmed_rows"] = int(transport_confirmed.sum())
    result["station_search_err_mm"] = [round(v, 1) for v in station_search_errs]
    result["station_injected_spans"] = station_injected_spans
    result["station_injected_note"] = ("round8_station_fix: 抓取尝试段的 pre-warp pair "
                                       "base_reference_se2 为同一常值站位时, 冻结段钉注入站位, "
                                       "不再重搜 (station_search_err_mm 对这些段为空)")
    result["branch_transplants"] = int(branch_transplants)
    result["branch_walk_rows"] = int(branch_walk_rows)
    result["station_search_note"] = ("抓取尝试段站位搜索 (±0.30m/yaw±15°, 包络硬界 IK) 后的最优"
                                     "max pad 误差; >0 即该站位下硬包络内的真实可达缺口")
    result["transport_confirmed_note"] = ("确认持物+离台 (seg_confirmed) 且底盘计划步进>0 的行数; "
                                          "transport_authorized_frames 仍为旧口径 (未钉住判断) 供对照")
    result["registered_windows"] = [[int(r["first"]), int(r["last"])] for r in registered_windows]
    result["loaded_pair_sha256"] = loaded_pair_sha256
    (out/"verdict.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

