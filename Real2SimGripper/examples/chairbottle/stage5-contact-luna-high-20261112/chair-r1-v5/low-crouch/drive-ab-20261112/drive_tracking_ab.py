"""Compare arm and torso command timing on a frozen package and IK plan."""
import argparse
from pathlib import Path
import sys


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path)
parser.add_argument('package', type=Path)
parser.add_argument('plan', type=Path)
parser.add_argument('out', type=Path)
parser.add_argument('mode', choices=('step', 'interpolated', 'endpoint_velocity', 'interpolated_acceleration'))
parser.add_argument('--gains', nargs=2, type=float, metavar=('STIFFNESS', 'DAMPING'))
parser.add_argument('--gains-joints', choices=('all', 'arm', 'torso'), default='all')
parser.add_argument('--hold-seat-base', action='store_true')
parser.add_argument('--plan-only', action='store_true')
parser.add_argument('--continuity', nargs=2, type=float, metavar=('WEIGHT', 'JOINT_STEP_DEG'))
args = parser.parse_args()
if args.out.exists():
    raise SystemExit(f'Output already exists: {args.out}')

source = args.source.resolve()
sys.path.insert(0, str(source.parent))
text = source.read_text(encoding='utf-8')


def replace_once(old, new):
    global text
    if text.count(old) != 1:
        raise ValueError(f'Expected one occurrence of {old!r}')
    text = text.replace(old, new, 1)


if args.mode != 'step':
    replace_once('        for sub in range(nsteps):\n', '''        arm_prev = q_plan[0] if i == 0 else issued_q[i-1]
        arm_delta = arm_target - arm_prev
        arm_velocity = arm_delta / (nsteps * scene.get_timestep())
        for sub in range(nsteps):
            arm_drive_target = arm_prev + arm_delta*(sub+1)/nsteps
            for j, position, velocity in zip(arm, arm_drive_target, arm_velocity):
                joints[j].set_drive_target(float(position))
                joints[j].set_drive_velocity_target(float(velocity))
''')
    if args.mode == 'endpoint_velocity':
        replace_once('arm_drive_target = arm_prev + arm_delta*(sub+1)/nsteps', 'arm_drive_target = arm_target')
    if args.mode == 'interpolated_acceleration':
        replace_once('        else:\n            joint.set_drive_property(stiffness=2400., damping=150.)',
                     '        elif i in arm:\n            joint.set_drive_property(stiffness=2400., damping=85., mode="acceleration")\n'
                     '        else:\n            joint.set_drive_property(stiffness=2400., damping=150.)')
if args.gains is not None:
    stiffness, damping = args.gains
    scope = {'all': 'arm', 'arm': 'arm[:6]', 'torso': 'arm[6:]'}[args.gains_joints]
    replace_once('        else:\n            joint.set_drive_property(stiffness=2400., damping=150.)',
                 f'        elif i in {scope}:\n            joint.set_drive_property(stiffness={stiffness}, damping={damping})\n'
                 '        else:\n            joint.set_drive_property(stiffness=2400., damping=150.)')
if args.hold_seat_base:
    replace_once('    commanded_base=base.copy()\n', '    commanded_base=base.copy()\n    base_setpoints=base.copy()\n')
    replace_once('        command_frames[i]=command\n', '''        base_setpoints[i]=base[command]
        if finish is not None and i>=seat_index:
            if release_ok is None or i-release_ok <= open_frames:
                base_setpoints[i]=base[seat_index]
            elif i-release_ok <= open_frames+blend_frames:
                base_setpoints[i]=(1-u)*base[seat_index]+u*base[command]
        command_frames[i]=command
''')
    replace_once('        previous_index=command_frames[max(0,i-1)]\n        previous = base[previous_index]',
                 '        previous_index=max(0,i-1)\n        previous = base_setpoints[previous_index]')
    replace_once('                old=planar_target[previous_index]\n                delta=planar_target[command]-old',
                 '                offset=np.r_[initial_xy, initial_yaw]\n'
                 '                old=base_setpoints[previous_index]+offset\n'
                 '                delta=base_setpoints[i]+offset-old')
    replace_once('base[command]-previous','base_setpoints[i]-previous')
    replace_once('    commanded_base=commanded_base[command_frames]','    commanded_base=base_setpoints')
if args.continuity is not None:
    weight, step_deg = args.continuity
    replace_once('w_cont=.7 if route is not None else 2.', f'w_cont={weight} if route is not None else 2.')
    replace_once('base_step_max=base_step_max, joint_step_max=10.,',
                 f'base_step_max=base_step_max, joint_step_max={step_deg},')

namespace = {'__file__': str(source), '__name__': 'drive_tracking_ab'}
exec(compile(text, str(source), 'exec'), namespace)
namespace['replay'](argparse.Namespace(package=args.package, output=args.out, base_lead=.35,
                                      source_window=None, base_station=None, plan_only=args.plan_only,
                                      plan=None if args.plan_only else args.plan, render_trace=None, render=False))
