from pathlib import Path

path = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py")
text = path.read_text()

def replace_once(old, new, label):
    global text
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one source match, found {count}")
    text = text.replace(old, new, 1)

replace_once("import argparse\n", "import argparse\nimport csv\n", "csv import")

old_measure = '''def measure_contacts(scene, impulses, case_columns, support_names, robot_links, unexpected=None):
    furniture = False
    chair_vertical = 0.
    for contact in scene.get_contacts():
        a, b = (body.get_entity().get_name() for body in contact.bodies)
        impulse = sum(np.linalg.norm(point.impulse) for point in contact.points)
        if a == 'case' or b == 'case':
            other = b if a == 'case' else a
            impulses[case_columns.get(other, len(case_columns))] += impulse
            if other == 'chair':
                chair_vertical += sum(abs(float(p.impulse[2])) for p in contact.points if abs(p.normal[2])>.8)
        if impulse > 1e-6:
            furniture |= (a in support_names and b in robot_links) or (b in support_names and a in robot_links)
            if unexpected is not None and (a in robot_links or b in robot_links):
                link, other = (a, b) if a in robot_links else (b, a)
                wheel_ground = other == 'ground' and link.startswith('wheel_motor_link')
                bottle_grip = other == 'case' and link in case_columns
                if not (wheel_ground or bottle_grip):
                    unexpected.add(tuple(sorted((a, b))))
    return furniture,chair_vertical
'''
new_measure = '''def measure_contacts(scene, impulses, case_columns, support_names, robot_links, unexpected=None):
    furniture = False
    support_vertical = {name: 0. for name in support_names}
    support_normals = {name: [] for name in support_names}
    for contact in scene.get_contacts():
        a, b = (body.get_entity().get_name() for body in contact.bodies)
        impulse = sum(np.linalg.norm(point.impulse) for point in contact.points)
        if a == 'case' or b == 'case':
            other = b if a == 'case' else a
            impulses[case_columns.get(other, len(case_columns))] += impulse
            if other in support_names:
                for point in contact.points:
                    normal = np.asarray(point.normal, dtype=float)
                    support_normals[other].append(normal)
                    if normal[2] > .8:
                        support_vertical[other] += abs(float(point.impulse[2]))
        if impulse > 1e-6:
            furniture |= (a in support_names and b in robot_links) or (b in support_names and a in robot_links)
            if unexpected is not None and (a in robot_links or b in robot_links):
                link, other = (a, b) if a in robot_links else (b, a)
                wheel_ground = other == 'ground' and link.startswith('wheel_motor_link')
                bottle_grip = other == 'case' and link in case_columns
                if not (wheel_ground or bottle_grip):
                    unexpected.add(tuple(sorted((a, b))))
    return furniture, support_vertical, support_normals
'''
replace_once(old_measure, new_measure, "contact reader")

replace_once("    chair_vertical=np.zeros(n)\n    chair_threshold=.5*.08*9.81*steps/250\n",
'''    chair_vertical=np.zeros(n)
    wood_vertical=np.zeros(n)
    desk_vertical=np.zeros(n)
    contact_substep_rows=[]
    chair_threshold=.5*.08*9.81*steps/250
    wood_threshold=.5*.08*9.81*steps/250
''', "support arrays")

replace_once("    release_ok=None\n    planned_release=int(np.flatnonzero(targets['grip_states']>=5)[0])\n",
'''    release_ok=None
    events=meta.get('multi_release_events', [])
    wood_event=next((event for event in events if event.get('event_id')=='wood_drop'), None)
    regrasp_event=next((event for event in events if event.get('event_id')=='wood_regrasp'), None)
    wood_release_ok=None
    wood_release_actual_gap=None
    regrasp_contact_source_frame=None
    regrasp_object_pose=None
    if wood_event is not None:
        wood_request=int(wood_event['request_frame'])
        wood_window_end=int(wood_event['source_window'][1])
        wood_support=str(wood_event['support_actor_id'])
        wood_seat_index=int(np.searchsorted(frames, int(wood_event['seat_frame_source'])))
    if regrasp_event is not None:
        regrasp_start,regrasp_end=map(int,regrasp_event['source_window'])
    planned_release=int(np.flatnonzero(targets['grip_states']>=5)[0])
''', "release event state")

replace_once("            measured = np.zeros(impulses.shape[1])\n            hit,load=measure_contacts(scene, measured, columns, supports, robot_links, unexpected)\n            furniture[i] += hit\n            chair_vertical[i]+=load\n            impulses[i] += measured\n            bilateral[i] += int(np.all(measured[:2] > 1e-6))\n            chair_only[i] += int(measured[3] > 1e-6 and not np.any(measured[[0, 1, 2, 4, 5]] > 1e-6))\n",
'''            measured = np.zeros(impulses.shape[1])
            hit,loads,normals=measure_contacts(scene, measured, columns, supports, robot_links, unexpected)
            furniture[i] += hit
            chair_vertical[i] += loads.get('chair', 0.)
            wood_vertical[i] += loads.get('table', 0.)
            desk_vertical[i] += loads.get('desk', 0.)
            impulses[i] += measured
            bilateral[i] += int(np.all(measured[:2] > 1e-6))
            chair_only[i] += int(measured[3] > 1e-6 and not np.any(measured[[0, 1, 2, 4, 5]] > 1e-6))
            def z_range(name):
                values=np.asarray(normals.get(name, ()), dtype=float)
                if values.size:
                    return float(values[:,2].min()),float(values[:,2].max())
                return float('nan'),float('nan')
            desk_zmin,desk_zmax=z_range('desk')
            wood_zmin,wood_zmax=z_range('table')
            white_zmin,white_zmax=z_range('chair')
            q_sub=robot.get_qpos()
            pitch_sub=np.degrees(lrt.torso_link_pitch(q_sub[arm[6:9]]))
            object_sub=case.get_pose().to_transformation_matrix()
            expected_support=('desk' if frames[i] < 42 else
                              'table' if wood_event is not None and wood_request <= frames[i] <= regrasp_end else
                              'chair' if frames[i] >= planned_release else 'airborne')
            contact_substep_rows.append([
                int(frames[i]),int(sub),int(nsteps),expected_support,'case',
                float(measured[0]),float(measured[1]),int(np.all(measured[:2] > 1e-6)),
                float(loads.get('desk',0.)),desk_zmin,desk_zmax,
                float(loads.get('table',0.)),wood_zmin,wood_zmax,
                float(loads.get('chair',0.)),white_zmin,white_zmax,
                *object_sub[:3,3].tolist(),*pitch_sub.tolist(),
                *q_sub[fingers].tolist(),
                *q_sub[planar].tolist() if planar else [float('nan')]*3
            ])
''', "physical substep readback")

replace_once("        pad_target=target_T[command].copy()\n        if finish is not None and i>=seat_index:\n",
'''        pad_target=target_T[command].copy()
        if wood_event is not None and wood_release_ok is None and i>=wood_request:
            command=wood_request
            base_target=base[wood_seat_index]
            arm_target=q_plan[wood_seat_index]
            gripper_target=targets['grip'][wood_request-1].copy()
            pad_target=target_T[wood_seat_index].copy()
        elif wood_event is not None and wood_release_ok is not None and i<regrasp_start:
            elapsed=i-wood_release_ok
            if elapsed < open_frames:
                base_target=base[wood_seat_index]
                arm_target=q_plan[wood_seat_index]
                pad_target=target_T[wood_seat_index].copy()
                gripper_target=np.full(2,wood_release_actual_gap+(.045-wood_release_actual_gap)*min(1.,(elapsed+1)/open_frames))
            else:
                gripper_target=np.full(2,.045)
        if (regrasp_event is not None and wood_release_ok is not None
                and i>regrasp_end and regrasp_contact_source_frame is None):
            command=regrasp_end
            base_target=base[regrasp_end]
            arm_target=q_plan[regrasp_end]
            gripper_target=targets['grip'][regrasp_end].copy()
            pad_target=target_T[regrasp_end].copy()
        if finish is not None and i>=seat_index:
''', "wood/regrasp command gate")

replace_once("        joint_state[i] = robot.get_qpos()\n\n    if planar:\n",
'''        joint_state[i] = robot.get_qpos()
        if (regrasp_event is not None and regrasp_contact_source_frame is None
                and regrasp_start <= int(frames[i]) <= regrasp_end and bilateral[i] > 0):
            regrasp_contact_source_frame=int(frames[i])
            regrasp_object_pose=actual_object[i].copy()

    if planar:
''', "regrasp contact confirmation")

replace_once("    if mobile_release is not None:\n        result.update(placement_support=mobile_release['support_name'],\n",
'''    if wood_event is not None:
        result.update(wood_release_support_actor_id=wood_support,
                      wood_release_authorized_source_frame=wood_release_ok,
                      wood_load_before_release_ns=None if wood_release_ok is None else
                          wood_vertical[max(0,wood_release_ok-3):wood_release_ok].tolist(),
                      wood_object_actor_id=wood_event.get('object_actor_id','case'),
                      wood_source_release_window=wood_event['source_window'],
                      wood_regrasp_contact_source_frame=regrasp_contact_source_frame,
                      wood_regrasp_object_actor_id=(regrasp_event or {}).get('object_actor_id','case'),
                      wood_support_impulse_frames=int(np.sum(wood_vertical[regrasp_start:planned_release] > 1e-6)),
                      desk_support_impulse_frames=int(np.sum(desk_vertical[:wood_request] > 1e-6)))
        if wood_release_ok is not None and regrasp_contact_source_frame is not None:
            a=int(np.searchsorted(frames,wood_release_ok))
            b=int(np.searchsorted(frames,regrasp_contact_source_frame))
            result['wood_regrasp_pose_change_mm']=float(np.linalg.norm(actual_object[b,:3,3]-actual_object[a,:3,3])*1000)
        result['training_data_pass'] &= wood_release_ok is not None and regrasp_contact_source_frame is not None
    if mobile_release is not None:
        result.update(placement_support=mobile_release['support_name'],
''', "cycle verdict fields")

replace_once("    if route is not None:\n        (out/'robot_contact_audit.json').write_text(json.dumps(unexpected_by_frame, indent=2)+'\\n')\n",
'''    if contact_substep_rows:
        columns_sub=[
            'source_frame','physics_substep','physics_substeps_in_frame','intended_support_actor_id','object_actor_id',
            'left_pad_impulse_Ns','right_pad_impulse_Ns','bilateral_same_substep',
            'desk_support_vertical_impulse_Ns','desk_normal_z_min','desk_normal_z_max',
            'wood_support_vertical_impulse_Ns','wood_normal_z_min','wood_normal_z_max',
            'white_support_vertical_impulse_Ns','white_normal_z_min','white_normal_z_max',
            'object_x_m','object_y_m','object_z_m','torso_pitch_1_deg','torso_pitch_2_deg','torso_pitch_3_deg',
            'finger_joint_1_rad','finger_joint_2_rad','planar_x','planar_y','planar_yaw']
        with (out/'contact_substeps.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(columns_sub);writer.writerows(contact_substep_rows)
    if route is not None:
        (out/'robot_contact_audit.json').write_text(json.dumps(unexpected_by_frame, indent=2)+'\\n')
''', "substep csv")

# The intended first release is evaluated from the preceding physical samples. A missing
# wood load keeps the held object at the seat and the fingers closed through the window.
replace_once("    for i, nsteps in enumerate(steps):\n        command=i\n",
'''    for i, nsteps in enumerate(steps):
        if (wood_event is not None and wood_release_ok is None and i>=wood_request
                and i<=wood_window_end and i>=3
                and np.all((wood_vertical[i-3:i]>=wood_threshold[i-3:i])
                           &(bilateral[i-3:i]>0)&(furniture[i-3:i]==0))):
            wood_release_ok=i
            wood_release_actual_gap=float(joint_state[i-1,fingers].max())
        command=i
''', "wood load gate")

# Emit the detailed event evidence as a sibling report with the physics trace.
replace_once("    (out/'verdict.json').write_text(json.dumps(result, indent=2)+'\\n')\n",
'''    if wood_event is not None:
        (out/'cycle_events.json').write_text(json.dumps({
            'wood_drop': {'source_window': wood_event['source_window'],
                          'support_actor_id': wood_support,
                          'object_actor_id': wood_event.get('object_actor_id','case'),
                          'authorized_source_frame': wood_release_ok,
                          'pre_open_support_vertical_impulse_Ns': None if wood_release_ok is None else
                              wood_vertical[max(0,wood_release_ok-3):wood_release_ok].tolist()},
            'wood_regrasp': {'source_window': regrasp_event['source_window'],
                             'support_actor_id': regrasp_event.get('support_actor_id','table'),
                             'object_actor_id': regrasp_event.get('object_actor_id','case'),
                             'first_bilateral_source_frame': regrasp_contact_source_frame,
                             'object_pose_unchanged_without_reset': regrasp_contact_source_frame is not None},
            'white_drop': {'source_window': (570,576), 'support_actor_id':'chair',
                           'object_actor_id':'case',
                           'authorized_source_frame': result.get('release_authorized_source_frame'),
                           'pre_open_support_vertical_impulse_Ns': result.get('placement_load_before_release_ns')}},
            indent=2)+'\\n')
    (out/'verdict.json').write_text(json.dumps(result, indent=2)+'\\n')
''', "event report")

path.write_text(text)
print("patched", path, "lines", len(text.splitlines()))