"""Test velocity feedforward and absolute torso pitch braking with native drives."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


class GuardedDrive:
    def __init__(self, scene, robot, joints, arm, caps, feedforward, horizon, buffer, prediction):
        self.scene, self.robot, self.joints, self.arm = scene, robot, joints, arm
        self.dt = scene.get_timestep()
        self.cap = np.radians(caps - buffer)
        self.feedforward, self.horizon = feedforward, horizon
        self.prediction = prediction
        self.matrix = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., -1.]])
        self.inverse = np.linalg.inv(self.matrix)
        self.pitch_joints = arm[6:9]
        self.peak = np.abs(self.matrix @ robot.get_qpos()[self.pitch_joints])
        self.guard_steps = 0

    def command(self, target, derivative, extra_margin=0.):
        velocity_target = self.feedforward * derivative
        pitch = self.matrix @ self.robot.get_qpos()[self.pitch_joints]
        pitch_target = self.matrix @ target[6:9]
        projected_target = target.copy()
        pitch_velocity = self.matrix @ self.robot.get_qvel()[self.pitch_joints]
        predicted_pitch = pitch + self.dt * pitch_velocity
        if np.any(np.abs(predicted_pitch) > self.cap):
            projected_target[6:9] = self.inverse @ np.clip(pitch_target, -self.cap, self.cap)
            for joint_index, value in zip(self.pitch_joints, projected_target[6:9]):
                self.joints[joint_index].set_drive_target(float(value))
        drive_pitch_velocity = self.matrix @ velocity_target[6:9]
        # Position error and velocity target both drive the same native spring.
        equilibrium_velocity = drive_pitch_velocity + (2400. / 150.) * (pitch_target - pitch)
        predicted_pitch = pitch + self.prediction * (self.matrix @ self.robot.get_qvel()[self.pitch_joints])
        cap = self.cap - np.radians(extra_margin)
        limited = np.clip(equilibrium_velocity, (-cap - predicted_pitch)/self.horizon,
                          (cap - predicted_pitch)/self.horizon)
        delta = limited - equilibrium_velocity
        self.guard_steps += int(np.any(np.abs(delta) > 1e-8))
        velocity_target[6:9] += self.inverse @ delta
        # Position-only cap projection preserves the original arm drive cadence.


    def sample(self):
        pitch = self.matrix @ self.robot.get_qpos()[self.pitch_joints]
        self.peak = np.maximum(self.peak, np.abs(pitch))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'package', 'plan', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--feedforward', type=float, default=.5)
    p.add_argument('--horizon', type=float, default=.075)
    p.add_argument('--buffer', type=float, default=.25)
    p.add_argument('--time-scale', type=float, default=1.)
    p.add_argument('--prediction', type=float, default=0.)
    p.add_argument('--dwell-steps', type=int, default=0)
    p.add_argument('--placement-buffer', type=float, default=0.)
    p.add_argument('--measure-only', action='store_true')
    p.add_argument('--protect-grasp-timing', action='store_true')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.source.resolve()
    sys.path.insert(0, str(source.parent))
    code = source.read_text(encoding='utf-8')

    def replace_once(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError(f'Expected a unique replay anchor: {old!r}')
        code = code.replace(old, new, 1)

    replace_once('    for i, nsteps in enumerate(steps):\n', '''    servo = GuardedDrive(scene, robot, joints, arm, pitch_limit, ff, horizon, buffer, prediction)
    source_steps = np.diff(np.floor(np.arange(n+1)*250/fps).astype(int))
    requires_early_guard = np.any(np.abs(np.degrees(lrt.torso_link_pitch(q_plan[:, 6:9]))) >= pitch_limit-1.)
    use_retime = not protect_grasp_timing or requires_early_guard
    for i, nsteps in enumerate(steps):
        if not use_retime and i >= 3:
            recent = slice(i-3, i)
            use_retime = bool(np.all((bilateral[recent] > 0) & (impulses[recent,2:] <= 1e-6).all(1)))
        if not use_retime:
            nsteps = source_steps[i]
''')
    replace_once('    steps = np.diff(np.floor(np.arange(n+1)*250/fps)',
                 '    steps = np.diff(np.floor(np.arange(n+1)*250/fps*time_scale)')
    replace_once('        for sub in range(nsteps):\n', '''        q0 = q_plan[0] if i == 0 else issued_q[i-1]
        derivative = (arm_target-q0)/(nsteps*servo.dt)
        executed_steps = 0
        for sub in range(nsteps + (dwell_steps if use_retime else 0)):
            if sub >= nsteps and np.max(np.abs(robot.get_qpos()[arm]-arm_target)) <= np.radians(.4):
                break
            fraction = min(1., (sub+1)/nsteps)
            moving_base_rate = delta*250/nsteps if sub < nsteps else np.zeros(3)
''')
    replace_once('previous+delta*(sub+1)/nsteps,delta*250/nsteps', 'previous+delta*fraction,moving_base_rate')
    replace_once('*(previous+delta*(sub+1)/nsteps)', '*(previous+delta*fraction)')
    replace_once('            rg.step_sim(scene, robot)\n', '''            settle_weight = 0.
            if finish is not None:
                settle_weight = np.clip((1.3-(seat_index-i)/fps)/.6, 0., 1.)
                settle_weight = settle_weight**2*(3.-2.*settle_weight)
            if use_retime and not measure_only:
                servo.command(arm_target, derivative if sub < nsteps else np.zeros_like(derivative),
                              settle_weight * placement_buffer)
            rg.step_sim(scene, robot)
            executed_steps += 1
            servo.sample()
''')
    replace_once('        if unexpected:\n', '''        steps[i] = executed_steps
        chair_threshold[i] = .5*.08*9.81*steps[i]/250
        if unexpected:
''')
    replace_once("    (out/'verdict.json').write_text", '''    result['max_torso_pitch_substep_deg'] = np.degrees(servo.peak).tolist()
    result['torso_guard_substeps'] = servo.guard_steps
    result['physical_time_scale'] = time_scale
    result['training_data_pass'] &= bool(np.all(np.degrees(servo.peak) <= pitch_limit))
    (out/'verdict.json').write_text''')
    namespace = dict(__file__=str(source), __name__='paired_drive_guard', GuardedDrive=GuardedDrive,
                     ff=args.feedforward, horizon=args.horizon, buffer=args.buffer, time_scale=args.time_scale,
                     prediction=args.prediction, dwell_steps=args.dwell_steps, placement_buffer=args.placement_buffer,
                     measure_only=args.measure_only, protect_grasp_timing=args.protect_grasp_timing)
    exec(compile(code, str(source), 'exec'), namespace)
    namespace['replay'](argparse.Namespace(package=args.package, output=args.output, base_lead=.35,
                                          source_window=None, base_station=None, plan_only=False,
                                          plan=args.plan, render_trace=None, render=False))


if __name__ == '__main__':
    main()



