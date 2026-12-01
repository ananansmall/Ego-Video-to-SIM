"""Continue the frozen 456 retarget into one SE(2) transit and a seated finish."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from build_paired_scene import interp, rigid, rotation_interp, svd_gripper_pose
from replay_paired_scene import build_scene, bp, lrt, package_sha256, rg, sapien
from refine_contact_windows import FINGER_HALF, ramp

SOURCE = Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/pickplace_456483158')
FROZEN_END = 90
SEAT_START = 178
BASE_ARRIVAL = 180
SEAT_FRAME = 222
RELEASE_FRAME = 230


def append_tail(targets, geometry, map_path):
    timeline = np.arange(285,300)
    assert np.array_equal(targets['src_frames'],np.arange(286))
    with np.load(map_path) as data:
        frame=data['source_frames']; w2c=data['w2c']
    R0=w2c[:, :3, :3].transpose(0,2,1)
    c0=-np.einsum('fij,fj->fi',R0,w2c[:, :3,3])
    S=np.asarray(geometry['scene_rotation'])
    R=rotation_interp(frame,S@R0,timeline)
    C=interp(frame,geometry['scene_scale']*(c0@S.T)+geometry['scene_translation'],timeline)
    camera=np.load(SOURCE/'camera/traj_c2w.npy')[timeline]
    joint=np.load(SOURCE/'hands/joint_xyz_world.npy')[timeline,1]
    valid=np.load(SOURCE/'hands/valid.npy')[timeline,1]
    if not valid.all() or not np.isfinite(joint).all():
        raise ValueError('Invalid source hand observation in the extension window')
    # Use same-frame camera coordinates and align only the relative tail at
    # F285. A global similarity between the two maps has a large residual.
    cam_joint=(joint-camera[:,None,:3,3])@camera[:, :3,:3]
    anchor_cam=(targets['world_joints'][-1]-C[0])@R[0]
    ratio=np.linalg.norm(anchor_cam[1:]-anchor_cam[:1],axis=1)/np.linalg.norm(cam_joint[0,1:]-cam_joint[0,:1],axis=1)
    scale=float(np.median(ratio))
    world=(scale*cam_joint)@np.swapaxes(R,1,2)+C[:,None,:]
    src_p,src_R,src_g=map(np.asarray,zip(*(svd_gripper_pose(j[0],j[4],j[8],'right') for j in world)))
    original=targets['T_world_pad_retarget'][-1]
    src_p+=rg.PAD_FWD*src_R[:,:,0]
    tail_R=src_R@(src_R[0].T@original[:3,:3])
    tail_p=original[:3,3]+src_p-src_p[0]
    tail_g=np.clip(targets['grip_retarget'][-1]+(src_g-src_g[0])[:,None],0,lrt.GRIP_MAX)
    world+=((targets['world_joints'][-1,[4,8]].mean(0)-world[0,[4,8]].mean(0)))[None,None,:]
    tail_pad=rigid(tail_R,tail_p)
    tail_root=rigid(tail_R,tail_p-rg.PAD_FWD*tail_R[:,:,0])
    tail_object=np.repeat(targets['T_world_object'][-1:],len(timeline),axis=0)
    local=np.einsum('fij,fki->fkj',tail_object[:,:3,:3],world-tail_object[:,None,:3,3])
    tail=dict(src_frames=timeline,valid=valid, R_c2w=R,t_c2w=C,world_joints=world,object_local_joints=local,
              T_world_gripper=tail_root,T_world_pad=tail_pad,T_world_pad_retarget=tail_pad,T_world_object=tail_object,
              T_gripper_object=np.linalg.inv(tail_root)@tail_object,T_pad_object=np.linalg.inv(tail_pad)@tail_object,
              pos=tail_root[:,:3,3],rot=tail_R,grip=tail_g,grip_retarget=tail_g,
              grip_states=np.full(len(timeline),5,dtype=int),contact_blend=np.zeros(len(timeline)))
    for key,value in tail.items():
        targets[key]=np.concatenate((targets[key],value[1:]),axis=0)
    return dict(source='EgoFound3R right MANO; per-frame camera coordinates in calibrated RAS; F285 anchored',
                frames=[286,299],valid_frames=int(valid[1:].sum()),hand_scale_at_anchor=scale)


def arm_info(robot):
    joints=robot.get_active_joints()
    names={j.get_name():i for i,j in enumerate(joints)}
    arm=[names[f'right_arm_joint{i+1}'] for i in range(6)]+[names[f'torso_joint{i+1}'] for i in range(4)]
    lim=np.vstack((bp._limits('right'),[joints[i].get_limits()[0] for i in arm[6:]]))
    q=robot.get_qpos()
    q[[names[f'left_arm_joint{i+1}'] for i in range(6)]]=rg.R1_LEFT_START
    robot.set_qpos(q)
    return arm,lim


def choose_seat(robot, arm, limits, scene, support, held, vertices, reference, seed, pick_yaw):
    low,high=limits.T
    tl,th=low[6:9],high[6:9]
    pitch=np.deg2rad([9.,11.,13.])
    lo,hi=np.r_[low[:6]+.02,[0.]*3,low[9]+.03],np.r_[high[:6]-.02,[1.]*3,high[9]-.03]

    def decode(x):
        return np.r_[x[:6],lrt.torso_pitch_coordinates(x[6:9],tl,th,pitch),x[9]]

    neutral=np.r_[seed[:6],lrt.torso_pitch_coordinates(seed[6:9],tl,th,pitch,encode=True),seed[9]]
    reports=[]
    rg_xyz=np.asarray(rg.R1_BASE_P)[:2]
    frame_R=Rotation.from_euler('z',support['yaw']).as_matrix()[:2,:2]
    open_q=.045
    for tilt in (0.,20.,34.,44.):
        seat=reference.copy()
        jaw=(seat@np.linalg.inv(held))[:3,1]
        seat[:3,:3]=Rotation.from_rotvec(np.deg2rad(tilt)*jaw).as_matrix()@seat[:3,:3]
        seat[2,3]=support['center'][2]-np.min(vertices@seat[2,:3])-.001
        pad=seat@np.linalg.inv(held)
        finger_clearance=pad[2,3]-support['center'][2]-np.abs(pad[2,:3])@FINGER_HALF-abs(pad[2,1])*(open_q+.003453)
        if finger_clearance<.0005:
            continue
        for x in (-.52,-.45,-.38,-.32):
            for dy in (.06,.14,.22):
                world=np.array([x,pad[1,3]+dy])
                local=(world-np.array(support['center'][:2]))@frame_R
                if np.all(np.abs(local)<np.asarray(support['half_extents'])+.10):
                    continue
                facing=np.arctan2(pad[1,3]-world[1],pad[0,3]-world[0])-np.pi/2
                for yaw in (facing,pick_yaw):
                    base=np.r_[world-rg_xyz,yaw]
                    robot.set_root_pose(bp.se2_pose(*base))

                    def residual(x):
                        q=decode(x)
                        p,R=bp._gripper_pad_fk(robot,'right',arm,q)
                        return np.r_[2.*(p-pad[:3,3]),.12*Rotation.from_matrix(pad[:3,:3].T@R).as_rotvec(),.003*(q-seed)]

                    def jac(x):
                        return np.column_stack([(residual(x+d)-residual(x-d))/.0002 for d in np.eye(len(x))*.0001])

                    fit=least_squares(residual,np.clip(neutral,lo,hi),bounds=(lo,hi),jac=jac,max_nfev=65)
                    q=decode(fit.x)
                    e=residual(fit.x)
                    pos=float(np.linalg.norm(e[:3])*.5)
                    ang=float(np.linalg.norm(e[3:6])/.12)
                    # Probe the actual support planes with the planned robot;
                    # include the full articulation, not just the pad center.
                    state=robot.get_qpos().copy()
                    robot.set_qvel(np.zeros_like(state))
                    for joint,value in zip(robot.get_active_joints(),state):
                        joint.set_drive_target(float(value))
                    rg.step_sim(scene,robot)
                    collisions=[]
                    for c in scene.get_contacts():
                        pair=[body.get_entity().get_name() for body in c.bodies]
                        if set(pair)&{'chair','table'} and any(np.linalg.norm(point.impulse)>1e-6 for point in c.points):
                            collisions.append('/'.join(sorted(pair)))
                    key=(bool(collisions),pos+.12*ang+.00015*tilt)
                    record=dict(base_world_xy=world.tolist(),base_yaw_deg=float(np.degrees(yaw+np.pi/2)),
                                tilt_deg=tilt,ik_mm=pos*1000,ik_deg=float(np.degrees(ang)),
                                finger_clearance_mm=finger_clearance*1000,collisions=sorted(set(collisions)))
                    reports.append((key,base,seat,pad,q,record))
    if not reports:
        raise ValueError('No chair approach fits the held object and finger clearance')
    return min(reports,key=lambda t:t[0]),[record[-1] for record in reports]


def finish(args):
    start,args_out=args.frozen.resolve(),args.output
    source=start/'refined'
    package=args_out/'refined'; package.mkdir(parents=True,exist_ok=False)
    for name in ('case_metric.obj','material.mtl','material_0.png'):
        shutil.copy2(source/name,package/name)
    geometry=json.loads((source/'geometry.json').read_text())
    with np.load(source/'paired_targets.npz') as original:
        targets={name:original[name] for name in original.files}
    tail=append_tail(targets,geometry,args.map)
    trace=np.load(start/'refined_replay/exec_trace.npz')
    previous=np.load(start/'refined_ik/ik_plan.npz')
    held_samples=trace['actual_gripper_object'][195:210]
    held=np.eye(4)
    held[:3,3]=np.median(held_samples[:,:3,3],axis=0)
    held[:3,:3]=Rotation.from_matrix(held_samples[:,:3,:3]).mean().as_matrix()
    supports=geometry['supports']
    scene,robot,_=build_scene(supports)
    arm,limits=arm_info(robot)
    assert np.array_equal(previous['arm_joint_indices'],arm)
    mesh=trimesh.load(package/'case_metric.obj',force='mesh',process=False)
    pick_base=previous['base_se2'][FROZEN_END]
    choice,reports=choose_seat(robot,arm,limits,scene,supports['chair'],held,mesh.vertices,
                              targets['T_world_object'][220],previous['arm_joint_targets'][225],pick_base[2])
    _,station,seat,pad,seat_q,seat_report=choice
    frames=targets['src_frames']
    base_ref=pick_base+ramp(frames,FROZEN_END,BASE_ARRIVAL)[:,None]*(station-pick_base)
    # Keep the previously retargeted approach and carry; change the final
    # approach only once the held object gets into the chair workspace.
    target=targets['T_world_pad']
    first_local=150
    blend=ramp(frames,first_local,SEAT_START)
    high=pad.copy(); high[2,3]+=.105
    target[first_local:SEAT_START+1,:3,3]=(1-blend[first_local:SEAT_START+1,None])*target[first_local:SEAT_START+1,:3,3]+blend[first_local:SEAT_START+1,None]*high[:3,3]
    local=np.arange(first_local,SEAT_START+1)
    delta=Rotation.from_matrix(np.swapaxes(target[local,:3,:3],1,2)@pad[:3,:3]).as_rotvec()
    target[local,:3,:3]=target[local,:3,:3]@Rotation.from_rotvec(blend[local,None]*delta).as_matrix()
    down=ramp(frames,SEAT_START+6,SEAT_FRAME)
    landing=np.arange(SEAT_START,RELEASE_FRAME+1)
    target[landing,:3,:3]=pad[:3,:3]
    target[landing,:3,3]=high[:3,3]+down[landing,None]*(pad[:3,3]-high[:3,3])
    back=pad.copy(); back[:3,3]+=[-.08,0.,.11]
    withdrawal=np.arange(RELEASE_FRAME+1,255)
    up=ramp(frames,RELEASE_FRAME+5,RELEASE_FRAME+24)
    target[withdrawal,:3,:3]=pad[:3,:3]
    target[withdrawal,:3,3]=pad[:3,3]+up[withdrawal,None]*(back[:3,3]-pad[:3,3])
    join=np.arange(255,275)
    blend_back=ramp(frames,254,274)
    target[join,:3,3]=back[:3,3]+blend_back[join,None]*(targets['T_world_pad_retarget'][join,:3,3]-back[:3,3])
    delta=Rotation.from_matrix(back[:3,:3].T@targets['T_world_pad_retarget'][join,:3,:3]).as_rotvec()
    target[join,:3,:3]=back[:3,:3]@Rotation.from_rotvec(blend_back[join,None]*delta).as_matrix()
    target[275:]=targets['T_world_pad_retarget'][275:]
    targets['contact_blend'][first_local:275]=1.
    targets['contact_blend'][275:]=0.
    targets['grip'][first_local:RELEASE_FRAME+1]=targets['grip'][FROZEN_END]
    targets['grip'][RELEASE_FRAME+1:255]=targets['grip'][FROZEN_END]+ramp(frames,RELEASE_FRAME,RELEASE_FRAME+8)[RELEASE_FRAME+1:255,None]*(.045-targets['grip'][FROZEN_END])
    targets['grip'][join]=.045+blend_back[join,None]*(targets['grip_retarget'][join]-.045)
    targets['grip'][275:]=targets['grip_retarget'][275:]
    targets['T_world_object'][first_local:SEAT_FRAME]=target[first_local:SEAT_FRAME]@held
    targets['T_world_object'][SEAT_FRAME:]=seat
    targets['T_pad_object']=np.linalg.inv(target)@targets['T_world_object']
    targets['T_gripper_object']=np.linalg.inv(targets['T_world_gripper'])@targets['T_world_object']
    with np.load(source/'paired_targets.npz') as frozen:
        for key in ('T_world_pad','grip','T_world_object'):
            if not np.array_equal(targets[key][:first_local],frozen[key][:first_local]):
                raise ValueError(f'Frozen source prefix was modified: {key}')
    np.savez_compressed(package/'paired_targets.npz',**targets)
    geometry['finish_456']=dict(frozen_run=str(start),frozen_target_through=first_local-1,frozen_ik_through=FROZEN_END,
        tail=tail,base_arrival_frame=BASE_ARRIVAL,seat_frame=SEAT_FRAME,release_earliest=RELEASE_FRAME,
        held_object_in_pad=held.tolist(),seat=seat_report,scene_asset=str(args.scene_asset.resolve()),
        physical_scene='calibrated support colliders plus same-video RGB-D GLB visual')
    (package/'geometry.json').write_text(json.dumps(geometry,indent=2)+'\n')
    (args_out/'seat_candidates.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps(geometry['finish_456'],indent=2),flush=True)
    use=slice(FROZEN_END+1,None)
    p=target[use,:3,3]; R=target[use,:3,:3]
    base,q,pe,oe=lrt.solve_wbc_track(robot,'right',arm,limits,base_ref[use,0],base_ref[use,1],list(zip(p,R)),p,
        bp.se2_pose,bp._gripper_pad_fk,w_pos=46.,w_ori=5.,w_base=9.,w_yaw=10.,w_posture=.12,w_limit=.65,
        w_cont=2.,n_local=1,n_rand=0,max_nfev=75,base_range=.0015,yaw_max=np.deg2rad(.20),ref_yaw=base_ref[use,2],
        base_step_max=.037,joint_step_max=6.,q_neutral=seat_q,torso_pitch=np.deg2rad([9.,11.,13.]),
        initial_state=np.r_[0.,0.,0.,previous['arm_joint_targets'][FROZEN_END]])
    # The base follows the planned SE(2) arc exactly, including the seated hold.
    base=base_ref[use]
    planned=args_out/'refined_ik'; planned.mkdir(exist_ok=False)
    cut=slice(0,FROZEN_END+1)
    np.savez_compressed(planned/'ik_plan.npz',source_frames=frames,package_sha256=package_sha256(package),
                        base_se2=np.vstack((previous['base_se2'][cut],base)),arm_joint_indices=arm,
                        arm_joint_targets=np.vstack((previous['arm_joint_targets'][cut],q)),
                        position_error_mm=np.r_[previous['position_error_mm'][cut],pe],
                        orientation_error_deg=np.r_[previous['orientation_error_deg'][cut],oe])
    print('Suffix IK p95 mm/deg',np.quantile(pe,.95),np.quantile(oe,.95),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('frozen','map','scene_asset','output'):
        p.add_argument(name,type=Path)
    finish(p.parse_args())
