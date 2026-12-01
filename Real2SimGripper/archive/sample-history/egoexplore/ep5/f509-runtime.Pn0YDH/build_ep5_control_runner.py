"""Make an isolated ep5 runner for the controller-only experiment."""

from pathlib import Path
import sys


source, destination = map(Path, sys.argv[1:])
code = source.read_text()


def replace(before, after):
    global code
    if code.count(before) != 1:
        raise ValueError(f'Runner source does not match expected input: {before}')
    code = code.replace(before, after)


replace('    for i, nsteps in enumerate(steps):', '''    control_start, control_end = args.control_window
    if not int(frames[0]) < control_start <= control_end < int(frames[-1]):
        raise ValueError('Control window needs a previous and a following source frame')
    control_ticks = []
    substep_time = np.r_[0, np.cumsum(steps)] / 250.
    plan_end_time = substep_time[1:]
    plan_velocity = np.gradient(q_plan, plan_end_time, axis=0)
    # Store paired input/output for each simulation tick, including both seams.
    for i, nsteps in enumerate(steps):''')
replace('''        for j, value in zip(arm, arm_target):
            joints[j].set_drive_target(float(value))
        for j, value in zip(fingers, gripper_target):''', '''        source_frame = int(frames[i])
        controlled = control_start <= source_frame <= control_end and args.arm_control != 'legacy'
        record = control_start - 1 <= source_frame <= control_end + 1
        if not controlled:
            for j, value in zip(arm, arm_target):
                joints[j].set_drive_target(float(value))
                if source_frame == control_end + 1 and args.arm_control != 'legacy':
                    joints[j].set_drive_velocity_target(0.)
        for j, value in zip(fingers, gripper_target):''')
replace('''        for sub in range(nsteps):
            if planar:''', '''        for sub in range(nsteps):
            u = (sub + 1) / nsteps
            arm_q_cmd = arm_target
            arm_dq_cmd = np.zeros_like(arm_target)
            if controlled:
                arm_dq_cmd = plan_velocity[i]
                if args.arm_control == 'hermite':
                    # Track from the preceding knot to the current knot at 250 Hz.
                    # Each knot still lands on the original source-frame timestamp.
                    duration = nsteps / 250.
                    q0, q1 = issued_q[i-1], arm_target
                    v0 = plan_velocity[i-1] if source_frame > control_start else np.zeros_like(arm_target)
                    v1 = plan_velocity[i] if source_frame < control_end else np.zeros_like(arm_target)
                    u2, u3 = u*u, u*u*u
                    arm_q_cmd = ((2*u3-3*u2+1)*q0 + (u3-2*u2+u)*duration*v0
                                 + (-2*u3+3*u2)*q1 + (u3-u2)*duration*v1)
                    arm_dq_cmd = ((6*u2-6*u)*q0 + (-6*u2+6*u)*q1)/duration \
                                 + (3*u2-4*u+1)*v0 + (3*u2-2*u)*v1
                for j, position, velocity in zip(arm, arm_q_cmd, arm_dq_cmd):
                    joints[j].set_drive_target(float(position))
                    joints[j].set_drive_velocity_target(float(velocity))
            if record:
                before_pos = robot.get_qpos()
                before_vel = robot.get_qvel()
                before_object = case.get_pose().to_transformation_matrix()
            if planar:''')
replace('''            chair_only[i] += int(measured[3] > 1e-6 and not np.any(measured[[0, 1, 2, 4, 5]] > 1e-6))''', '''            chair_only[i] += int(measured[3] > 1e-6 and not np.any(measured[[0, 1, 2, 4, 5]] > 1e-6))
            if record:
                control_ticks.append((int(frames[i]), int(frames[command]), sub,
                    substep_time[i] + sub/250., substep_time[i] + (sub+1)/250.,
                    before_pos, before_vel, before_object,
                    arm_q_cmd.copy(), arm_dq_cmd.copy(), gripper_target.copy(),
                    (previous+delta*u).copy(), (delta*250/nsteps).copy(),
                    robot.get_qpos(), robot.get_qvel(), case.get_pose().to_transformation_matrix(),
                    measured.copy(), load))''')
replace("    trace_path = out/'exec_trace.npz'", '''    fields = ('source_frame', 'command_source_frame', 'substep', 'state_time_s', 'result_time_s',
              'qpos_in', 'qvel_in', 'object_pose_in', 'arm_position_cmd', 'arm_velocity_cmd',
              'finger_position_cmd', 'planar_position_cmd', 'planar_velocity_cmd',
              'qpos_out', 'qvel_out', 'object_pose_out', 'contact_impulse_out', 'support_impulse_out')
    np.savez_compressed(out/'controller_io.npz',
                        **{k: np.asarray(v) for k,v in zip(fields, zip(*control_ticks))},
                        joint_names=np.array([j.get_name() for j in joints]),
                        arm_indices=arm, finger_indices=fingers, planar_indices=planar,
                        contact_columns=np.array([*columns, 'other']), mode=args.arm_control)
    result['arm_control'] = args.arm_control
    result['arm_control_window'] = list(args.control_window)
    trace_path = out/'exec_trace.npz' ''')
replace("    mode = parser.add_mutually_exclusive_group()", '''    parser.add_argument('--arm-control', choices=('legacy', 'velocity', 'hermite'), default='legacy')
    parser.add_argument('--control-window', type=int, nargs=2, default=(499, 520))
    mode = parser.add_mutually_exclusive_group()''')
compile(code, str(destination), 'exec')
destination.write_text(code)
