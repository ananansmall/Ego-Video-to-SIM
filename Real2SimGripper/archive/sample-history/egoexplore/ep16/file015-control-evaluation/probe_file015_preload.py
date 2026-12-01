"""Use a measured-pinch preload and a longer endpoint hold on the existing bench."""
from pathlib import Path
import sys

original, output = map(Path, sys.argv[1:3])
mode = sys.argv[3] if len(sys.argv) > 3 else "hermite"
if mode not in ("hermite", "ruckig"):
    raise ValueError("Expected hermite or ruckig")
text = original.read_text()
old = '''    for k in range(1,3):
        joints[names[f"right_gripper_finger_joint{k}"]].set_drive_target(float(openings[frame][k-1]))
    close_records=[]
    for step in range(150):
        rg.step_sim(scene,robot,1)
        cs=contact_rows(scene)
        close_records.append({"step":step,"contacts":cs,"bottle_position_m":bottle.get_pose().p.tolist(),"bottle_pose":bottle.get_pose().to_transformation_matrix().tolist(),"robot_qpos":robot.get_qpos().tolist()})'''
new = '''    finger_ids=[names[f"right_gripper_finger_joint{k}"] for k in range(1,3)]
    finger_links=[f"right_gripper_finger_link{k}" for k in range(1,3)]
    grip=np.full(2,.045)
    nominal=np.asarray(openings[frame],float)
    required=MASS*9.81/(2*.5)*1.2
    normal=np.zeros(2)
    stable=0
    close_records=[]
    for step in range(500):
        if step < 200:
            grip=np.maximum(nominal, grip-.05*DT)
        else:
            wanting=normal<required
            grip=np.maximum(nominal-.003,grip-.006*DT*wanting)
        for idx, value in zip(finger_ids,grip):
            joints[idx].set_drive_target(float(value))
        rg.step_sim(scene,robot,1)
        cs=contact_rows(scene)
        normal[:]=0.
        for contact in scene.get_contacts():
            pair={body.get_entity().get_name() for body in contact.bodies}
            if "file015_bottle" not in pair:
                continue
            for i,name in enumerate(finger_links):
                if name in pair:
                    normal[i]+=sum(abs(float(np.dot(p.normal,p.impulse))) for p in contact.points)/DT
        if max(normal)>3:
            raise RuntimeError(f"Bench pinch cap exceeded: {normal}")
        stable=stable+1 if min(normal)>=required else 0
        close_records.append({"step":step,"contacts":cs,"finger_normal_N":normal.tolist(),
          "finger_command_m":grip.tolist(),"bottle_position_m":bottle.get_pose().p.tolist(),
          "bottle_pose":bottle.get_pose().to_transformation_matrix().tolist(),"robot_qpos":robot.get_qpos().tolist()})
        if stable>=20:
            break
    if stable<20:
        (out/"preload_timeout.json").write_text(json.dumps(close_records,indent=2))
        raise RuntimeError(f"Stable pinch was not reached: {normal}")'''
if text.count(old) != 1:
    raise ValueError("The frozen bench source changed")
text = text.replace(old, new).replace(
    'lift_target=target.copy(); lift_target[:3,3]+=np.array([0.,0.,.05])',
    'lift_target=pad_closed.copy(); lift_target[:3,3]+=np.array([0.,0.,.05])').replace(
    "for step in range(180):\n            alpha=(step+1)/180.",
    '''for step in range(500):
            u=min((step+1)/300.,1.)
            alpha=u*u*(3-2*u)
            velocity=(6*u-6*u*u)/(300*DT)*(q_lift-start)''').replace(
    "for idx,val in zip(selected,tgt): joints[idx].set_drive_target(float(val))\n            for k,idx in enumerate(finger_ids): joints[idx].set_drive_target(float(openings[frame][k]))",
    '''for idx,val,v in zip(selected,tgt,velocity):
                joints[idx].set_drive_target(float(val))
                joints[idx].set_drive_velocity_target(float(v))
            for idx,val in zip(finger_ids,grip):
                joints[idx].set_drive_target(float(val))''')
if mode == "ruckig":
    text = text.replace(
        '''        for step in range(500):
            u=min((step+1)/300.,1.)
            alpha=u*u*(3-2*u)
            velocity=(6*u-6*u*u)/(300*DT)*(q_lift-start)''',
        '''        import ruckig
        speed=ruckig.InputParameter(1)
        speed.current_position=[0.]
        speed.target_position=[1.]
        speed.max_velocity=[1.75]
        speed.max_acceleration=[6.]
        speed.max_jerk=[60.]
        speed.minimum_duration=1.2
        phase=ruckig.Trajectory(1)
        status=ruckig.Ruckig(1,DT).calculate(speed,phase)
        if status != ruckig.Result.Working or not np.isclose(phase.duration,1.2):
            raise RuntimeError(f"Unmatched Ruckig comparison time: {status} {phase.duration}")
        for step in range(500):
            position, rate, _=phase.at_time(min((step+1)*DT,phase.duration))
            alpha=position[0]
            velocity=rate[0]*(q_lift-start)''')
compile(text,str(output),"exec")
output.write_text(text)
