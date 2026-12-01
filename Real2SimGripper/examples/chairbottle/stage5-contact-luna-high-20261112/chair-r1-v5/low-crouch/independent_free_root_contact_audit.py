import json,sys,tempfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import sapien.core as sapien
repo=Path.cwd()
out=repo/'examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch'
sys.path.insert(0,str(repo/'scripts/compat'))
import robotwin_r1_duck_grasp as rg
source=json.loads((out/'independent_native_fk_candidates.json').read_text())
scene=rg.setup_scene(sapien.Engine())
with tempfile.TemporaryDirectory(prefix='r1-free-root-pair-') as tmp:
    absolute=Path(tmp)/'r1.urdf'
    rg.make_r1_urdf_abs(source['robot_urdf_path'],str(absolute))
    loader=scene.create_urdf_loader()
    loader.fix_root_link=False
    robot=loader.load(str(absolute))
material=scene.create_physical_material(1.,.9,0.)
for name in ('wood','white','desk'):
    actor=scene.create_actor_builder()
    actor.add_nonconvex_collision_from_file(source['collision_assets'][name]['path'],material=material)
    actor.build_static(name=name)
joints=robot.get_active_joints()
names=[j.get_name() for j in joints]
links={l.get_name() for l in robot.get_links()}
wheels={f'wheel_motor_link{i}' for i in range(1,4)}
reports=[]
for cid in ('wood_base_1','white_wide_2'):
    c=next(v for v in source['candidates'] if v['candidate_id']==cid)
    T=np.asarray(c['root_transform'])
    q=np.array([dict(zip(c['joint_names'],c['qpos']))[name] for name in names])
    for i,name in enumerate(names):
        if 'gripper_finger_joint' in name:q[i]=.045
    robot.set_root_pose(sapien.Pose(T[:3,3],Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]))
    robot.set_qpos(q)
    robot.set_qvel(np.zeros_like(q))
    robot.set_root_linear_velocity(np.zeros(3))
    robot.set_root_angular_velocity(np.zeros(3))
    for j,v in zip(joints,q):
        j.set_drive_property(stiffness=3000.,damping=150.)
        j.set_drive_target(float(v))
    rows=[]; violations={}
    for step in range(500):
        scene.step()
        xyz=robot.get_root_pose().p
        R=robot.get_root_pose().to_transformation_matrix()[:3,:3]
        tilt=float(np.degrees(np.arccos(np.clip(R[2,2],-1,1))))
        wheel_load={w:0. for w in wheels}
        for contact in scene.get_contacts():
            a,b=[body.get_entity().get_name() for body in contact.bodies]
            if not ({a,b}&links):continue
            impulse=sum(float(np.linalg.norm(pt.impulse)) for pt in contact.points)
            # retain any reported contact even at near-zero impulse
            other=b if a=='ground' else a
            if 'ground' in (a,b) and other in wheels:
                wheel_load[other]+=impulse
            else:
                key=' | '.join(sorted((a,b)))
                entry=violations.setdefault(key,dict(frames=0,peak_impulse_ns=0.))
                entry['frames']+=1
                entry['peak_impulse_ns']=max(entry['peak_impulse_ns'],impulse)
        rows.append([*xyz,tilt,*[wheel_load[w] for w in sorted(wheels)]])
    arr=np.asarray(rows,dtype=float); tail=arr[-125:]
    row=dict(candidate_id=cid,root_fixed=False,steps=500,all_three_wheel_support_tail_steps=int((tail[:,4:]>1e-6).all(1).sum()),
      root_final_xyz_m=arr[-1,:3].tolist(),root_xy_range_tail_mm=(np.ptp(tail[:,:2],axis=0)*1000).tolist(),
      max_root_tilt_deg=float(arr[:,3].max()),final_root_tilt_deg=float(arr[-1,3]),unintended_contact_pairs=violations)
    reports.append(row)
    print(json.dumps(row),flush=True)
(out/'independent_free_root_contact_audit.json').write_text(json.dumps(reports,indent=2)+'\n')

