from pathlib import Path
import json
p=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py')
s=p.read_text()
def sub(old,new,count=1):
    global s
    n=s.count(old)
    if n!=count: raise SystemExit(f'expected {count} matches, found {n}: {old[:90]!r}')
    s=s.replace(old,new,count)
sub("""                    normal = np.asarray(point.normal, dtype=float)
                    support_normals[other].append(normal)
                    if normal[2] > .8:
                        support_vertical[other] += abs(float(point.impulse[2]))""",
"""                    sign = 1. if a == 'case' else -1.
                    normal = sign*np.asarray(point.normal, dtype=float)
                    support_normals[other].append(normal)
                    if normal[2] > .8:
                        support_vertical[other] += max(0., sign*float(point.impulse[2]))""")
sub("""    regrasp_contact_source_frame=None
    regrasp_object_pose=None""",
"""    regrasp_contact_source_frame=None
    regrasp_object_pose=None
    carried_contact_active=False
    contact_loss_source_frame=None
    contact_loss_phase=None
    contact_loss_grip=None""")
sub("""and np.all((wood_vertical[i-3:i]>=wood_threshold[i-3:i])
                           &(bilateral[i-3:i]>0)&(furniture[i-3:i]==0))):""",
"""and np.all((wood_vertical[i-3:i]>=wood_threshold[i-3:i])
                           &(bilateral[i-3:i]==steps[i-3:i])&(furniture[i-3:i]==0))
                and contact_loss_source_frame is None):""")
sub("""if release_ok is None and np.all((chair_vertical[i-3:i]>=chair_threshold[i-3:i])
                                             &(bilateral[i-3:i]>0)&(furniture[i-3:i]==0)):
                release_ok=i""",
"""if release_ok is None and contact_loss_source_frame is None and np.all(
                    (chair_vertical[i-3:i]>=chair_threshold[i-3:i])
                    &(bilateral[i-3:i]==steps[i-3:i])&(furniture[i-3:i]==0)):
                release_ok=i""")
sub("""        if finish is not None and i>=seat_index:
            # Seat and lift IK are both solved at this station.""",
"""        if finish is not None and i>=seat_index and (wood_event is None or
                (wood_release_ok is not None and regrasp_contact_source_frame is not None)):
            # Seat and lift IK are both solved at this station.""")
sub("""        if release_ok is not None:
            gripper_target=np.maximum(gripper_target, np.full(2, .045))
        command_frames[i]=command""",
"""        if contact_loss_source_frame is not None:
            hold=contact_loss_source_frame
            command=hold
            base_target=commanded_base[hold].copy()
            arm_target=issued_q[hold].copy()
            pad_target=issued_pad[hold].copy()
            gripper_target=np.minimum(issued_grip[hold], contact_loss_grip)
        if release_ok is not None and contact_loss_source_frame is None:
            gripper_target=np.maximum(gripper_target, np.full(2, .045))
        command_frames[i]=command""")
sub("""            *q_sub[fingers].tolist(),
                *q_sub[planar].tolist() if planar else [float('nan')]*3
            ])""",
"""            *q_sub[fingers].tolist(),
                *(q_sub[planar].tolist() if planar else [float('nan')]*3)
            ])""")
# Add continuous bilateral carry loss detection at physical substep granularity.
sub("""            bilateral[i] += int(np.all(measured[:2] > 1e-6))
            chair_only[i] += int(measured[3] > 1e-6 and not np.any(measured[[0, 1, 2, 4, 5]] > 1e-6))""",
"""            bilateral_substep=bool(np.all(measured[:2] > 1e-6))
            bilateral[i] += int(bilateral_substep)
            chair_only[i] += int(measured[3] > 1e-6 and not np.any(measured[[0, 1, 2, 4, 5]] > 1e-6))""")
sub("""            object_sub=case.get_pose().to_transformation_matrix()
            expected_support=('desk' if frames[i] < 42 else""",
"""            object_sub=case.get_pose().to_transformation_matrix()
            source_frame=int(frames[i])
            object_bottom_sub=float(np.min(vertices@object_sub[2,:3])+object_sub[2,3])
            if (source_frame>=24 and source_frame<wood_request if wood_event is not None
                    else source_frame>=24) and bilateral_substep:
                carried_contact_active=True
            if (regrasp_event is not None and regrasp_start<=source_frame<=regrasp_end
                    and bilateral_substep):
                carried_contact_active=True
            if wood_release_ok is not None and source_frame>=wood_release_ok and source_frame<regrasp_start:
                carried_contact_active=False
            if release_ok is not None and source_frame>=release_ok:
                carried_contact_active=False
            carry_phase=('table-to-wood' if source_frame>=42 and
                         (wood_event is None or source_frame<wood_request) else
                         'wood-to-white' if regrasp_contact_source_frame is not None and
                         source_frame>regrasp_contact_source_frame and source_frame<planned_release else None)
            support_present=any(loads.get(name,0.)>1e-6 for name in ('desk','table','chair'))
            expected_floor=(float(supports['desk']['center'][2]) if carry_phase=='table-to-wood'
                            else float(supports['table']['center'][2]) if carry_phase=='wood-to-white'
                            else -float('inf'))
            airborne=carry_phase is not None and not support_present and object_bottom_sub>expected_floor+.001
            if (airborne and carried_contact_active and not bilateral_substep
                    and contact_loss_source_frame is None):
                contact_loss_source_frame=source_frame
                contact_loss_phase=carry_phase
                contact_loss_grip=np.minimum(np.asarray(issued_grip[i]),robot.get_qpos()[fingers].copy())
            expected_support=('desk' if frames[i] < 42 else""")
# Record actual current loss in verdict and fail the candidate.
sub("""        result.update(wood_release_support_actor_id=wood_support,
                      wood_release_authorized_source_frame=wood_release_ok,""",
"""        result.update(wood_release_support_actor_id=wood_support,
                      wood_release_authorized_source_frame=wood_release_ok,
                      carry_contact_loss_source_frame=contact_loss_source_frame,
                      carry_contact_loss_phase=contact_loss_phase,""")
sub("""        result['training_data_pass'] &= wood_release_ok is not None and regrasp_contact_source_frame is not None""",
"""        result['training_data_pass'] &= (wood_release_ok is not None and
                                           regrasp_contact_source_frame is not None and
                                           contact_loss_source_frame is None)""")
# Store a precise event ledger even when an event gate is missed.
sub("""            'wood_drop': {'source_window': wood_event['source_window'],
                          'support_actor_id': wood_support,""",
"""            'wood_drop': {'source_window': wood_event['source_window'],
                          'support_actor_id': wood_support,
                          'seat_frame_source': wood_seat_index and int(frames[wood_seat_index]),""")
# ensure explicit metadata for the wood seating source frame
meta_path=p.parent/'package'/'geometry.json'
meta=json.loads(meta_path.read_text())
for event in meta.get('multi_release_events',[]):
    if event.get('event_id')=='wood_drop':
        event.setdefault('seat_frame_source',198)
    event.setdefault('source_actor_id','plastic bottle_inst0')
meta_path.write_text(json.dumps(meta,indent=2)+'\n')
p.write_text(s)
print('patched isolated replay and package geometry')