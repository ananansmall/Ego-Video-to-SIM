"""One-step exact-mesh robot/furniture/bottle collision audit at low-crouch poses."""
import hashlib, json, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import sapien.core as sapien

repo=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
out=repo/'examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch'
sys.path.insert(0,str(repo/'scripts/compat'))
import robotwin_r1_duck_grasp as rg

src=json.loads((out/'independent_native_fk_candidates.json').read_text())
engine=sapien.Engine(); scene=rg.setup_scene(engine)
material=scene.create_physical_material(1.,.9,0.)
for name in ('wood','white','desk'):
    b=scene.create_actor_builder();b.add_nonconvex_collision_from_file(src['collision_assets'][name]['path'],material=material);b.build_static(name=name)
bb=scene.create_actor_builder();bb.add_convex_collision_from_file(src['collision_assets']['bottle']['path'],material=material);bottle=bb.build_static(name='bottle')
with tempfile.TemporaryDirectory(prefix='r1-low-crouch-collision-') as tmp:
    urdf=Path(tmp)/'r1.urdf';rg.make_r1_urdf_abs(src['robot_urdf_path'],str(urdf))
    loader=scene.create_urdf_loader();loader.fix_root_link=False;robot=loader.load(str(urdf))
joints=robot.get_active_joints(); names=[j.get_name() for j in joints]
robot_links={l.get_name() for l in robot.get_links()};wheels={f'wheel_motor_link{i}' for i in range(1,4)}
allowed_gripper={'right_gripper_link','right_gripper_finger_link1','right_gripper_finger_link2'}
reports=[]
for cid in ('wood_base_1','white_wide_1'):
    c=next(x for x in src['candidates'] if x['candidate_id']==cid)
    T=np.asarray(c['root_transform'],float); qmap=dict(zip(c['joint_names'],c['qpos']))
    q=np.asarray([qmap[n] for n in names],float)
    for i,n in enumerate(names):
        if 'gripper_finger_joint' in n:q[i]=.045
    robot.set_root_pose(sapien.Pose(T[:3,3],Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]))
    robot.set_root_linear_velocity(np.zeros(3));robot.set_root_angular_velocity(np.zeros(3))
    robot.set_qpos(q);robot.set_qvel(np.zeros_like(q))
    for j,v in zip(joints,q):j.set_drive_property(stiffness=3000.,damping=150.);j.set_drive_target(float(v))
    p=np.asarray(c['target_pad_world_position_m'],float)-[0.,0.,.055]
    bottle.set_pose(sapien.Pose(p=p))
    scene.step()
    pairs=[];violations=[]
    for contact in scene.get_contacts():
        a,b=(x.get_entity().get_name() for x in contact.bodies)
        if not ({a,b}&robot_links):continue
        other=b if a in robot_links else a
        robot_link=a if a in robot_links else b
        impulse=sum(float(np.linalg.norm(pt.impulse)) for pt in contact.points)
        rec=dict(link=robot_link,other=other,points=len(contact.points),impulse_ns=impulse)
        pairs.append(rec)
        allowed=(other=='ground' and robot_link in wheels) or (other=='bottle' and robot_link in allowed_gripper)
        if not allowed:violations.append(rec)
    reports.append(dict(candidate_id=cid,root_fixed=False,step_count=1,fingers_open_q=.045,
        bottle_static_for_collision_snapshot=True,bottle_pose_center_m=p.tolist(),
        allowed_contact_pairs={'wheel_ground':sorted(wheels),'right_gripper_bottle':sorted(allowed_gripper)},
        contacts=pairs,unexpected_robot_contacts=violations))
result=dict(scene_sha256=hashlib.sha256(Path(src['scene_glb']).read_bytes()).hexdigest(),
    collision_asset_sha256={k:hashlib.sha256(Path(v['path']).read_bytes()).hexdigest() for k,v in src['collision_assets'].items()},
    robot_urdf_sha256=hashlib.sha256(Path(src['robot_urdf_path']).read_bytes()).hexdigest(),
    robot_srdf_loaded=False,collision_filter='temporary r1.urdf has no neighboring r1.srdf; all nonadjacent self-collision pairs active; parent-child pairs filtered by SAPIEN',
    candidates=reports)
(out/'scene_collision_audit_white_wide1.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
