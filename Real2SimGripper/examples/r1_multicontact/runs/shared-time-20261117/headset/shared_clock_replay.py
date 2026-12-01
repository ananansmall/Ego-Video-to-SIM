from argparse import ArgumentParser, Namespace
from pathlib import Path
import hashlib
import sys
import types

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[5]
RUNTIME = ROOT / "examples/r1_multicontact"
sys.path.insert(0, str(RUNTIME))
DT = .004


def links(path):
    # For this R1 archive the four torso joints follow right-arm joints in the
    # issued array. Use world link pitch, rather than three independent angles.
    path = np.array(path, dtype=float, copy=True)
    path[:, 9:12] = np.cumsum(path[:, 9:12] * [1, 1, -1], axis=1)
    return path


def timing(frozen, base, arm):
    """Redistribute integer physics ticks inside the observed free carry span."""
    steps = frozen["physics_substeps"].copy()
    no_support = frozen["support_impulse_by_name"].sum(axis=0) <= 1e-6
    held = frozen["held_plan_right"].astype(bool)
    contact = frozen["bilateral_substeps"] > 0
    safe = held & contact & no_support & (frozen["support_collision_substeps"] == 0)
    n = len(safe)
    edges = np.flatnonzero(np.diff(np.r_[False, safe, False]))
    margin = int(np.ceil(.2 * float(frozen["source_fps"])))
    intervals = []
    path = links(np.column_stack((base, arm)))
    diff = np.diff(path, axis=0, prepend=path[:1])
    for start, end in zip(edges[::2], edges[1::2]):
        start, end = start + margin, end - margin
        if end - start < 24:
            continue
        sl = slice(start, end)
        old = steps[sl].copy()
        x = np.linspace(0, 1, len(old))
        basis = np.sin(np.pi * x[:, None] * np.arange(1, 10)[None, :]) * np.sin(np.pi*x[:,None])
        inside = slice(start-3, end+3)

        def derivatives(count):
            h = count * DT
            rate = diff[inside] / h[:, None]
            mid = (h[1:] + h[:-1]) * .5
            accel = np.diff(rate, axis=0) / mid[:, None]
            jerk = np.diff(accel, axis=0) / ((mid[1:] + mid[:-1]) * .5)[:,None]
            return accel, jerk

        orig = steps[inside].copy()
        orig_a, orig_j = derivatives(orig)
        a_scale = np.maximum(np.quantile(np.abs(orig_a), .85, axis=0), .04)
        j_scale = np.maximum(np.quantile(np.abs(orig_j), .85, axis=0), 1.)
        group_weights = np.r_[.25, .25, .5, np.full(6, .12), np.full(3, .33), np.full(path.shape[1]-12, .10)]

        def loss(count):
            accel, jerk = derivatives(count)
            ae, je = np.abs(accel/a_scale), np.abs(jerk/j_scale)
            return float(np.mean((np.sqrt(1 + ae**2) - 1) @ group_weights)
                         + .35*np.mean((np.sqrt(1 + je**2) - 1) @ group_weights))

        def durations(c):
            w = np.exp(basis@c - np.max(basis@c))
            return (w / w.sum()) * old.sum()

        def evaluate(c):
            floats = durations(c)
            count = orig.astype(float)
            count[3:-3] = floats
            timing_change = np.cumsum(floats-old) * DT
            bounds = np.maximum(6-floats, 0)**2 + np.maximum(floats-12, 0)**2
            rough = np.mean(np.diff(floats)**2)
            return loss(count) + .35*np.mean((timing_change/.10)**2) + 4*np.mean(bounds) + .04*rough

        solution = minimize(evaluate, np.zeros(basis.shape[1]), method="L-BFGS-B",
                            bounds=[(-.40, .40)]*basis.shape[1])
        floats = durations(solution.x)
        floor = np.floor(floats).astype(int)
        floor[np.argsort(-(floats-floor))[:int(old.sum()-floor.sum())]] += 1
        candidate = orig.copy()
        candidate[3:-3] = floor
        # Refine in integer ticks while preserving elapsed time and proximity
        # to the smooth shared clock produced by the continuous solve.
        def integer_score(count):
            error = np.cumsum(count[3:-3]-old)*DT
            return loss(count) + .35*np.mean((error/.10)**2)

        if np.min(floor) < 6 or np.max(floor) > 12 or integer_score(candidate) >= integer_score(orig):
            candidate = orig.copy()
        value = integer_score(candidate)
        for _ in range(8):
            improved = False
            for k in range(4, len(candidate)-4):
                for v in (k+1, k-1):
                    if candidate[k] < 7 or candidate[v] > 11:
                        continue
                    candidate[k] -= 1
                    candidate[v] += 1
                    score = integer_score(candidate)
                    if score < value - 1e-8:
                        value = score
                        improved = True
                    else:
                        candidate[k] += 1
                        candidate[v] -= 1
            if not improved:
                break
        steps[sl] = candidate[3:-3]
        assert steps[sl].sum() == old.sum()
        intervals.append((int(start), int(end), float(loss(orig)), float(loss(candidate))))
    assert steps.sum() == frozen["physics_substeps"].sum()
    return steps, intervals


def run(args):
    frozen = np.load(args.baseline, allow_pickle=False)
    controls = frozen if args.controls is None else np.load(args.controls, allow_pickle=False)
    if not np.array_equal(controls["source_frames"], frozen["source_frames"]):
        raise ValueError("controls do not share the frozen source timeline")
    base = controls["base_se2_target"]
    arm = controls["arm_joint_targets"]
    if base.shape != frozen["base_se2_target"].shape or arm.shape != frozen["arm_joint_targets"].shape:
        raise ValueError("control shapes differ from the frozen replay")
    if not np.isfinite(base).all() or not np.isfinite(arm).all():
        raise ValueError("controls must be finite")
    if args.clock is not None:
        with np.load(args.clock, allow_pickle=False) as clock:
            if not np.array_equal(clock["source_frames"], frozen["source_frames"]):
                raise ValueError("clock does not share the frozen source timeline")
            scheduled = clock["physics_substeps"].copy()
        if (scheduled.shape != frozen["physics_substeps"].shape
                or not np.issubdtype(scheduled.dtype, np.integer) or np.any(scheduled <= 0)
                or scheduled.sum() != frozen["physics_substeps"].sum()):
            raise ValueError("invalid clock allocation")
        intervals = []
    elif args.retime:
        scheduled, intervals = timing(frozen, base, arm)
        print("Optimized free-carry intervals [start,end), command objective:", intervals, flush=True)
    else:
        scheduled, intervals = frozen["physics_substeps"], []

    source_path = RUNTIME / "replay_multicontact.py"
    original = source_path.read_text()
    source = original
    start = source.index("    base_ref = np.asarray")
    end = source.index("    initial_xy =", start)
    source = source[:start] + (
        "    if not np.array_equal(frozen['arm_joint_indices'], arm):\n"
        "        raise ValueError('frozen active joint order changed')\n"
        "    base, q_plan = frozen_base, frozen_arm\n"
        "    base_ref = original_base_ref = base\n"
        "    station_phase = np.arange(n, dtype=float)\n"
        "    pos_error = ori_error = np.full(n, np.nan)\n"
        "    optimized_motion_rows = 0\n\n"
    ) + source[end:]
    start = source.index("        if i and (support != seat_hold_support")
    end = source.index("        if right_holding and opening and not current_auth", start)
    source = source[:start] + (
        "        delta = base[i] - previous_base\n"
        "        delta_arm = q_plan[i] - previous_arm\n"
        "        issued_base[i] = base[i]\n"
        "        issued_arm[i] = q_plan[i]\n"
    ) + source[end:]

    def replace_once(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"production replay sentinel changed: {old!r}")
        source = source.replace(old, new)

    replace_once("steps = np.diff(np.floor(np.arange(n+1)*250/playback_fps).astype(int))",
                 "steps = scheduled\n    motor_cmd = q.copy()\n    index = -1\n    q_cmd_250 = np.empty((sum(steps), len(joints)))\n    q_actual_250 = np.empty_like(q_cmd_250)\n    object_250 = np.empty((sum(steps), 4, 4))\n    pad_250 = np.empty_like(object_250)\n    evidence_250 = np.zeros((sum(steps), 7))")
    replace_once("            rg.step_sim(scene, robot)\n", """            index += 1
            motor_cmd[fingers] = desired_width
            motor_cmd[left_fingers] = left_command
            motor_cmd[arm] = previous_arm+delta_arm*u
            motor_cmd[planar] = previous_base+delta*u+base_offset
            q_cmd_250[index] = motor_cmd
            rg.step_sim(scene, robot)
            q_actual_250[index] = robot.get_qpos()
            object_250[index] = body.get_pose().to_transformation_matrix()
            pad_250[index] = pad_link.entity.get_pose().to_transformation_matrix()
            pad_250[index,:3,3] += pad_250[index,:3,0]*rg.PAD_FWD
""")
    replace_once("            support_collision_substeps[i] += int(robot_hit_support)\n", """            support_collision_substeps[i] += int(robot_hit_support)
            evidence_250[index] = (len(sub_fingers), sub_load, robot_hit_support, ground_hit,
                              has_other_object_contact, current_auth, len(sub_left))
""")
    replace_once("    result = dict(runtime=", """    np.savez_compressed(out/"physical_250hz.npz", cmd_q=q_cmd_250, actual_q=q_actual_250,
        object_pose=object_250, pad_pose=pad_250, contact=evidence_250,
        contact_fields=np.array(["right_finger_count", "designated_support_vertical_impulse_ns",
                                 "robot_furniture_hit", "object_ground_hit", "other_object_contact",
                                 "opening_authorized_at_start_of_source_row", "left_finger_count"]),
        time_s=(np.arange(len(q_cmd_250))+1)/250, source_frame=np.repeat(frames, steps),
        joint_names=np.array(list(ji)), retimed_intervals=np.asarray(intervals),
        production_sha256=production_sha, frozen_path=str(frozen_file),
        controls_path=str(controls_file))
    result = dict(runtime=""")
    module = types.ModuleType("trial_runtime")
    module.__dict__.update(__file__=str(source_path), frozen=frozen, frozen_base=base,
                           frozen_arm=arm, scheduled=scheduled, intervals=intervals,
                           production_sha=hashlib.sha256(original.encode()).hexdigest(),
                           frozen_file=args.baseline.resolve(),
                           controls_file=(args.controls or args.baseline).resolve())
    exec(compile(source, str(source_path), "exec"), module.__dict__)
    with np.load(args.probe, allow_pickle=False) as probe:
        module.replay(Namespace(package=args.package, speed=1., stable_support_frames=3,
                                support_fraction=None, progressive_motion=True),
                      args.output, probe)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("package", "baseline", "probe", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--controls", type=Path)
    clock = cli.add_mutually_exclusive_group()
    clock.add_argument("--retime", action="store_true")
    clock.add_argument("--clock", type=Path, help="Reuse the exact integer step schedule from this replay trace")
    run(cli.parse_args())
