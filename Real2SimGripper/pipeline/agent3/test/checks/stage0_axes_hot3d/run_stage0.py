import argparse
import functools
import runpy
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("repo", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--left-seed-poses", type=Path, help="Diagnostic: seed only the unobserved initial left arm")
a, flags = ap.parse_known_args()
s = runpy.run_path(str(a.repo / "pipeline/agent3/stage0/stage0_render.py"))
lrt = s["lrt"]
original = lrt.solve_wbc_track

@functools.wraps(original)
def capture(robot, side, selected, limits, *args, **kwargs):
    if a.left_seed_poses:
        with np.load(a.left_seed_poses, allow_pickle=False) as data:
            assert kwargs["secondary_tgt"][0] is None
            first = next(i for i, target in enumerate(kwargs["secondary_tgt"]) if target is not None)
            assert first == np.flatnonzero(data["left_valid"])[0]
            seed = kwargs["initial_seed"].copy()
            seed[-6:] = np.clip(data["independent_bounded_q"][first], limits[-6:, 0], limits[-6:, 1])
            kwargs["initial_seed"] = seed
    result = original(robot, side, selected, limits, *args, **kwargs)
    base, arm, _, _ = result
    q = np.tile(robot.get_qpos(), (len(base), 1))
    q[:, selected] = arm
    joints = robot.get_active_joints()
    actual_limits = np.vstack([joints[i].get_limits()[0] for i in selected])
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "commands.npz", base=base, arm=arm, q=q,
                        selected=selected, solver_limits=limits, actual_limits=actual_limits,
                        joint_names=[j.get_name() for j in joints], q_neutral=kwargs["q_neutral"],
                        seed=kwargs["initial_seed"], joint_step_max=kwargs["joint_step_max"],
                        weights=[kwargs["w_pos"], kwargs["w_ori"]])
    return result

lrt.solve_wbc_track = capture
sys.argv = ["stage0_render.py", "--out", str(a.out), *flags]
s["main"]()
