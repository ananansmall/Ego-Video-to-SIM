"""Create an isolated force-hold variant of the verified MuJoCo fixture."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", type=Path)
p.add_argument("out", type=Path)
a = p.parse_args()
program = a.source.read_text()
loop = '        data.ctrl[acts["drive_finger_0"]],data.ctrl[acts["drive_finger_1"]]=qt\n'
additional = '''        if step >= 120:
            # Divide a 3x vertical load margin between the two pads.
            hold_force = 3 * MASS * abs(model.opt.gravity[2]) / (2 * FRICTION)
            for i in range(2):
                joint = joints[f"finger_{i}"]
                data.ctrl[acts[f"drive_finger_{i}"]] = data.qpos[qadr[f"finger_{i}"]]
                data.qfrc_applied[model.jnt_dofadr[joint]] = -hold_force
'''
if program.count(loop) != 1:
    raise ValueError("Could not locate the intended jaw control loop")
program = program.replace(loop, loop+additional)
compile(program, str(a.out), "exec")
a.out.write_text(program)
