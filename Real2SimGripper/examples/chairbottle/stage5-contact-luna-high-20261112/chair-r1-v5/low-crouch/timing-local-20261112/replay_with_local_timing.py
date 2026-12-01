"""Retain pickup cadence and allocate physics substeps to measured tracking lag."""
import argparse
from pathlib import Path
import sys

import numpy as np


class LocalTiming:
    pitch_map = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., -1.]])
    joint_from_pitch = np.linalg.inv(pitch_map)

    def __init__(self, robot, joints, arm, limits, args):
        self.robot, self.joints, self.arm = robot, joints, arm
        self.limits = np.radians(limits)
        self.args = args
        self.peaks = np.abs(self.pitch_map @ robot.get_qpos()[arm[6:9]])
        self.changed = False
        self.braked = 0
        self.slow = []
        self.brake_axes = np.asarray(args.brake_axes, dtype=bool)
        if args.wrist_compensation:
            self.model = robot.create_pinocchio_model()
            self.wrist = next(i for i, link in enumerate(robot.get_links()) if link.get_name()=='right_gripper_link')

    def steps(self, source_frame, steps, target, previous, phase_locked):
        if phase_locked:
            return steps
        q = self.robot.get_qpos()[self.arm]
        speed = self.robot.get_qvel()[self.arm]
        p = self.pitch_map @ q[6:9]
        forecast = p + .04 * (self.pitch_map @ speed[6:9])
        pitch_goal = self.pitch_map @ target[6:9]
        approaching = np.any((np.abs(forecast) > self.limits - np.radians(self.args.near)) &
                             (np.abs(pitch_goal) > np.abs(p) - np.radians(.1)))
        moving = np.max(np.abs(target - previous)) > np.radians(.25)
        late = np.max(np.abs(q - previous)) > np.radians(self.args.lag)
        if (approaching and moving) or (late and moving):
            result = max(steps, round(steps * self.args.scale))
            self.slow.append([int(source_frame), steps, result, bool(approaching), bool(late)])
            return result
        return steps

    def velocity(self, target, derivative, scale, phase_locked):
        arm = self.arm
        q = self.robot.get_qpos()[arm[6:9]]
        dq = self.robot.get_qvel()[arm[6:9]]
        pitch = self.pitch_map @ q
        projected = pitch + self.args.prediction*(self.pitch_map @ dq)
        dangerous = self.brake_axes & (np.abs(projected) > self.limits-np.radians(self.args.near))
        v = self.args.feedforward * derivative if scale > 1 and not phase_locked else np.zeros(len(arm))
        if self.args.brake and np.any(dangerous):
            desired_pitch = self.pitch_map @ target[6:9]
            equilibrium = self.pitch_map @ v[6:9] + 16. * (desired_pitch-pitch)
            cap = self.limits-np.radians(self.args.buffer)
            correction = np.clip(equilibrium, (-cap-projected)/.075, (cap-projected)/.075)-equilibrium
            correction = np.where(dangerous, correction, 0.)
            self.braked += int(np.any(np.abs(correction) > 1e-8))
            torso_correction = self.joint_from_pitch @ correction
            v[6:9] += torso_correction
            if self.args.wrist_compensation and np.any(torso_correction):
                self.model.compute_full_jacobian(self.robot.get_qpos())
                jacobian = self.model.get_link_jacobian(self.wrist, False)
                right = jacobian[:, arm[:6]]
                twist = jacobian[:, arm[6:9]] @ torso_correction
                compensation = np.linalg.solve(right.T@right + .001*np.eye(6), -right.T@twist)
                v[:6] += np.clip(self.args.wrist_compensation*compensation, -.9, .9)
        changed = bool(np.any(v))
        if changed or self.changed:
            for j, vel in zip(arm, v):
                self.joints[j].set_drive_velocity_target(float(vel))
        self.changed = changed

    def measure(self):
        self.peaks = np.maximum(self.peaks, np.abs(self.pitch_map@self.robot.get_qpos()[self.arm[6:9]]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'package', 'plan', 'baseline_trace', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--near', type=float, default=1.)
    p.add_argument('--lag', type=float, default=2.5)
    p.add_argument('--scale', type=float, default=2.)
    p.add_argument('--feedforward', type=float, default=.0)
    p.add_argument('--prediction', type=float, default=.05)
    p.add_argument('--buffer', type=float, default=.55)
    p.add_argument('--brake', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--brake-axes', nargs=3, type=int, choices=(0,1), default=[1,1,1])
    p.add_argument('--after-grasp-only', action='store_true')
    p.add_argument('--wrist-compensation', type=float, default=0.)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path.insert(0, str(args.source.resolve().parent))
    with np.load(args.baseline_trace, allow_pickle=False) as baseline:
        grasp = np.flatnonzero(baseline['bilateral'] > 0)
        lifted = np.flatnonzero((baseline['bilateral'] > 0) &
                                (baseline['contact_impulses'][:, 2:] <= 1e-6).all(1))
        if not len(grasp) or not len(lifted):
            raise ValueError('Baseline needs measured grasp and lift')
        lock = tuple(map(int, baseline['source_frames'][[max(0, grasp[0]-4), min(len(baseline['bilateral'])-1, lifted[0]+1)]]))
        baseline_frames = baseline['source_frames']
    code = args.source.read_text(encoding='utf-8')

    def replace(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError(f'Expected unique replay anchor: {old}')
        code = code.replace(old, new, 1)

    replace('    for i, nsteps in enumerate(steps):', '''    if not np.array_equal(frames, baseline_frames):
        raise ValueError('Baseline and replay frame sequence differ')
    local = LocalTiming(robot, joints, arm, pitch_limit, local_args)
    for i, nsteps in enumerate(steps):''')
    replace('        for sub in range(nsteps):', '''        source_steps = int(nsteps)
        phase_locked = (local_args.after_grasp_only or lock[0] <= frames[i]) and frames[i] <= lock[1]
        prior_arm = issued_q[i-1] if i else q_plan[0]
        nsteps = local.steps(frames[i], source_steps, arm_target, prior_arm, phase_locked)
        steps[i] = nsteps
        chair_threshold[i] = .5*.08*9.81*nsteps/250
        velocity_ff = (arm_target-prior_arm)*250/nsteps
        for sub in range(nsteps):''')
    replace('            rg.step_sim(scene, robot)', '''            local.velocity(arm_target, velocity_ff, nsteps/source_steps, phase_locked)
            rg.step_sim(scene, robot)
            local.measure()''')
    replace("    (out/'verdict.json').write_text", '''    result['max_torso_pitch_substep_deg'] = np.degrees(local.peaks).tolist()
    result['training_data_pass'] &= bool(np.all(np.degrees(local.peaks) <= pitch_limit))
    result['protected_grasp_source_frames'] = list(lock)
    result['timing_changed_source_frames'] = len(local.slow)
    result['braked_substeps'] = local.braked
    (out/'local_timing.json').write_text(json.dumps(dict(locked_source_frames=lock, slowed_frames=local.slow), indent=2)+'\\n')
    (out/'verdict.json').write_text''')
    ns = dict(__file__=str(args.source.resolve()), __name__='local_timing', LocalTiming=LocalTiming,
              lock=lock, baseline_frames=baseline_frames, local_args=args)
    exec(compile(code, str(args.source), 'exec'), ns)
    ns['replay'](argparse.Namespace(package=args.package, output=args.output, base_lead=.35,
                                    source_window=None, base_station=None, plan_only=False,
                                    plan=args.plan, render_trace=None, render=False))


if __name__ == '__main__':
    main()
