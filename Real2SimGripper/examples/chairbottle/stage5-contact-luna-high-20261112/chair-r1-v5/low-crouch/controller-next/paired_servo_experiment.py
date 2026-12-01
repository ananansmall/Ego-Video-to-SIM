"""Run the paired replay with inertia feedforward and torso braking constraints."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


class TrackingServo:
    def __init__(self, robot, scene, joint_indices, model_path, pitch_limits, frequency, guard):
        self.robot, self.scene = robot, scene
        self.model = robot.create_pinocchio_model()
        self.indices = np.asarray(joint_indices)
        self.mass_indices = np.ix_(self.indices, self.indices)
        self.dt = scene.get_timestep()
        self.omega = frequency
        self.pitch_cap = np.radians(pitch_limits) - np.radians(guard)
        self.pitch_matrix = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., -1.]])
        self.inverse_pitch = np.linalg.inv(self.pitch_matrix)
        limits = {joint.attrib['name']: joint.find('limit').attrib
                  for joint in ET.parse(model_path).getroot().findall('joint') if joint.find('limit') is not None}
        joints = robot.get_active_joints()
        self.effort = np.array([float(limits[joints[i].get_name()]['effort']) for i in joint_indices])
        self.speed = np.array([float(limits[joints[i].get_name()]['velocity']) for i in joint_indices])
        self.saturated = np.zeros(len(joint_indices), dtype=int)
        self.peak = np.zeros(3)
        self.braking_steps = 0
        self.step_count = 0
        for i in joint_indices:
            joints[i].set_drive_property(stiffness=0., damping=0.)
        self.previous_speed = np.zeros(len(joint_indices))

    def step(self, target, speed, next_speed):
        q, velocity = self.robot.get_qpos(), self.robot.get_qvel()
        indices = self.indices
        feedforward = (next_speed - self.previous_speed) / self.dt
        self.previous_speed = next_speed
        acceleration = feedforward + self.omega**2 * (target - q[indices])
        acceleration += 2. * self.omega * (speed - velocity[indices])
        # Bound the predicted link-pitch motion in absolute coordinates.
        pitch = self.pitch_matrix @ q[indices[6:9]]
        pitch_velocity = self.pitch_matrix @ velocity[indices[6:9]]
        pitch_acceleration = self.pitch_matrix @ acceleration[6:9]
        brake = self.omega
        center = -2. * brake * pitch_velocity - brake**2 * pitch
        bounded = np.clip(pitch_acceleration, center - brake**2 * self.pitch_cap,
                          center + brake**2 * self.pitch_cap)
        self.braking_steps += int(np.any(np.abs(bounded - pitch_acceleration) > 1e-8))
        acceleration[6:9] = self.inverse_pitch @ bounded
        acceleration = np.clip(acceleration, (-self.speed - velocity[indices])/self.dt,
                               (self.speed - velocity[indices])/self.dt)
        passive = self.robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
        inertia = self.model.compute_generalized_mass_matrix(q)[self.mass_indices]
        requested = passive[indices] + inertia @ acceleration
        self.saturated += np.abs(requested) > self.effort
        passive[indices] = np.clip(requested, -self.effort, self.effort)
        self.robot.set_qf(passive)
        self.scene.step()
        self.step_count += 1
        self.peak = np.maximum(self.peak, np.abs(self.pitch_matrix @ self.robot.get_qpos()[indices[6:9]]))

    def report(self):
        return dict(max_torso_pitch_substep_deg=np.degrees(self.peak).tolist(),
                    effort_saturation_steps=self.saturated.tolist(), braking_steps=self.braking_steps,
                    substeps=self.step_count, servo_frequency_rad_s=self.omega)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('package', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frequency', type=float, default=32.)
    parser.add_argument('--guard', type=float, default=.15)
    parser.add_argument('--feedforward', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.source.resolve()
    sys.path.insert(0, str(source.parent))
    code = source.read_text(encoding='utf-8')

    def replace_once(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError(f'Replay source anchor changed: {old!r}')
        code = code.replace(old, new, 1)

    replace_once('    for i, nsteps in enumerate(steps):\n', '''    servo = TrackingServo(robot, scene, arm, bp.R1_URDF, pitch_limit, servo_frequency, servo_guard)
    for i, nsteps in enumerate(steps):
''')
    replace_once('        for sub in range(nsteps):\n', '''        q0 = q_plan[0] if i == 0 else issued_q[i-1]
        frame_speed = (arm_target-q0)/(nsteps*servo.dt)
        for sub in range(nsteps):
''')
    replace_once('            rg.step_sim(scene, robot)\n', '''            ratio = (sub+1)/nsteps
            drive_speed = frame_speed if servo_feedforward else np.zeros_like(frame_speed)
            servo.step(q0+(arm_target-q0)*ratio, drive_speed, drive_speed)
''')
    replace_once('    (out/\'verdict.json\').write_text', '''    (out/'servo_substeps.json').write_text(json.dumps(servo.report(), indent=2)+'\\n')
    (out/'verdict.json').write_text''')
    namespace = {'__file__': str(source), '__name__': 'paired_servo_experiment', 'TrackingServo': TrackingServo,
                 'servo_frequency': args.frequency, 'servo_guard': args.guard, 'servo_feedforward': args.feedforward}
    exec(compile(code, str(source), 'exec'), namespace)
    namespace['replay'](argparse.Namespace(package=args.package, output=args.output, base_lead=.35,
                                          source_window=None, base_station=None, plan_only=False,
                                          plan=args.plan, render_trace=None, render=False))


if __name__ == '__main__':
    main()
