"""Replay with local substep expansion near torso demand or tracking lag."""
import argparse
from pathlib import Path
import sys
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "package", "plan", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--pitch-margin", type=float, default=2.0)
    p.add_argument("--tracking-rad", type=float, default=0.04)
    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--max-substeps", type=int, default=20)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.scale < 1 or args.max_substeps < 1:
        raise ValueError("scale must be >= 1 and max-substeps must be positive")
    source = args.source.resolve()
    sys.path.insert(0, str(source.parent))
    code = source.read_text(encoding="utf-8")

    def replace_once(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError(f"Expected unique replay anchor: {old!r}")
        code = code.replace(old, new, 1)

    replace_once("    steps = np.diff(np.floor(np.arange(n+1)*250/fps).astype(int))", "    steps = np.diff(np.floor(np.arange(n+1)*250/fps).astype(int))\n    source_steps = steps.copy()\n    local_timing_frames = []\n    max_source_substeps = int(steps.max())")
    replace_once("        issued_grip[i]=gripper_target\n", """        issued_grip[i]=gripper_target
        requested_pitch = np.abs(np.degrees(lrt.torso_link_pitch(arm_target[6:9])))
        actual_pitch = np.abs(np.degrees(lrt.torso_link_pitch(robot.get_qpos()[arm[6:9]])))
        tracking_error = float(np.max(np.abs(robot.get_qpos()[arm] - arm_target)))
        pitch_near_limit = bool(np.any(np.maximum(requested_pitch, actual_pitch) >= pitch_limit - pitch_margin))
        tracking_lag = tracking_error >= tracking_rad
        if pitch_near_limit or tracking_lag:
            steps[i] = min(max_substeps, int(np.ceil(source_steps[i] * scale)))
            local_timing_frames.append((int(frames[i]), int(source_steps[i]), int(steps[i]),
                                        requested_pitch.tolist(), actual_pitch.tolist(), tracking_error,
                                        "pitch+lag" if pitch_near_limit and tracking_lag else
                                        "pitch" if pitch_near_limit else "lag"))
        nsteps = int(steps[i])
        chair_threshold[i] = .5*.08*9.81*steps[i]/250
""")
    replace_once("    (out/'verdict.json').write_text", """    result['source_physics_substeps'] = int(source_steps.sum())
    result['local_timing_physics_substeps'] = int(steps.sum())
    result['local_timing_added_substeps'] = int(steps.sum() - source_steps.sum())
    result['local_timing_max_source_substeps'] = max_source_substeps
    result['local_timing_triggered_frames'] = local_timing_frames
    result['local_timing_triggered_frame_count'] = len(local_timing_frames)
    (out/'verdict.json').write_text""")
    namespace = dict(__file__=str(source), __name__="paired_scene_local_timing",
                     pitch_margin=args.pitch_margin, tracking_rad=args.tracking_rad,
                     scale=args.scale, max_substeps=args.max_substeps)
    exec(compile(code, str(source), "exec"), namespace)
    namespace["replay"](argparse.Namespace(package=args.package, output=args.output,
        base_lead=.35, source_window=None, base_station=None, plan_only=False,
        plan=args.plan, render_trace=None, render=False))


if __name__ == "__main__":
    main()
