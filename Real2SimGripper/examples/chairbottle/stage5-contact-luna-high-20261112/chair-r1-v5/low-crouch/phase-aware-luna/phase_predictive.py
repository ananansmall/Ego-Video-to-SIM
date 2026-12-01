"""Shape pre-contact torso pitch before the first measured cap violation."""
import argparse
from pathlib import Path
import sys
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "package", "plan", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.source.resolve()
    sys.path.insert(0, str(source.parent))
    code = source.read_text(encoding="utf-8")
    anchor = "        arm_target=(1-alpha)*q_plan[command]+alpha*q_plan[next_command]\n"
    replacement = anchor + """        if 216 <= frames[i] <= 221:
            torso_map = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., -1.]])
            torso_pitch = torso_map @ arm_target[6:9]
            torso_pitch[2] = np.radians(np.interp(frames[i], [216, 221], [16.0, 17.8]))
            arm_target[6:9] = np.linalg.solve(torso_map, torso_pitch)
"""
    if code.count(anchor) != 1:
        raise ValueError("Expected unique arm target anchor")
    code = code.replace(anchor, replacement, 1)
    namespace = dict(__file__=str(source), __name__="paired_scene_phase_predictive")
    exec(compile(code, str(source), "exec"), namespace)
    namespace["replay"](argparse.Namespace(package=args.package, output=args.output,
        base_lead=.35, source_window=None, base_station=None, plan_only=False,
        plan=args.plan, render_trace=None, render=False))


if __name__ == "__main__":
    main()

