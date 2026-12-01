"""R1 IK/FK replay of the HOT3D wrist test on one fixed, repeatable fixture."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

root=Path(__file__).resolve().parents[5]
common=root/"examples/r1_multicontact"
sys.path.insert(0,str(common))
from replay_multicontact import _build_scene, bp, rg


def object_trajectory(clip, frames):
    matrices=[]
    with tarfile.open(clip) as tar:
        for row in frames:
            data=json.load(tar.extractfile(f"{row:06d}.objects.json"))
            mug=next(x for group in data.values() for x in group
                     if str(x["object_uid"])=="117658302265452")
            pose=mug["T_world_from_object"]
            T=np.eye(4)
            T[:3,:3]=Rotation.from_quat(np.asarray(pose["quaternion_wxyz"])[[1,2,3,0]]).as_matrix()
            T[:3,3]=pose["translation_xyz"]
            matrices.append(T)
    return np.stack(matrices)


def solve(scene_robot, q_seed, pad, grip):
    scene, robot=scene_robot
    names={j.get_name():i for i,j in enumerate(robot.get_active_joints())}
    arm=[names[f"right_arm_joint{i}"] for i in range(1,7)]
    fingers=[names[f"right_gripper_finger_joint{i}"] for i in (1,2)]
    robot.set_root_pose(sapien.Pose())
    robot.set_qpos(q_seed)
    lo,hi=np.asarray(bp._limits("right")).T
    waiting=q_seed[arm].copy()
    out=np.tile(q_seed,(len(pad),1))
    fk=np.tile(np.eye(4),(len(pad),1,1))
    max_step=np.deg2rad(10.)
    for i,T in enumerate(pad):
        low,high=lo,hi
        if i:
            low=np.maximum(lo,waiting-max_step)
            high=np.minimum(hi,waiting+max_step)
        waiting=bp.limit_aware_resolve(robot,"right",arm,waiting,low,high,
                                      w_pos=42.,w_ori=4.,
                                      target=(T[:3,3],T[:3,:3]),seed=waiting)
        out[i,arm]=waiting
        out[i,fingers]=grip[i]
        p,R=bp._gripper_pad_fk(robot,"right",arm,waiting)
        fk[i,:3,3],fk[i,:3,:3]=p,R
    return out,fk


def symmetric_stats(pad, fk):
    err=np.linalg.norm(fk[:,:3,3]-pad[:,:3,3],axis=1)*1000
    ori=np.rad2deg(Rotation.from_matrix(fk[:,:3,:3]@pad[:,:3,:3].transpose(0,2,1)).magnitude())
    return {
        "all_position_mm_p95":float(np.quantile(err,.95)),
        "all_orientation_deg_p95":float(np.quantile(ori,.95)),
        "bilateral_window_position_mm_p95":float(np.quantile(err[:20],.95)),
        "bilateral_window_orientation_deg_p95":float(np.quantile(ori[:20],.95)),
    }


def main(inputs,clip,out):
    with np.load(inputs,allow_pickle=False) as data:
        frames=data["source_frames"].astype(int)
        before=data["pad_before"]
        after=data["pad_after"]
        opening_before=data["grip_before"]
        opening_after=data["grip_after"]
    assert np.array_equal(frames,np.arange(len(frames))) and len(frames)>=20
    assert before.shape==after.shape==(len(frames),4,4)
    assert opening_before.shape==opening_after.shape==(len(frames),2)
    assert np.allclose(before[:,:3,3],after[:,:3,3])
    assert np.isfinite(before).all() and np.isfinite(after).all()
    source_r1=common/"runs/progressive-body-20261117/headset-protected/multicontact_trace.npz"
    with np.load(source_r1,allow_pickle=False) as source:
        q_seed=source["q_actual"][0].copy()
        seed_pad=source["actual_pad"][0].copy()
    fixture_from_source=seed_pad@np.linalg.inv(before[0])
    cup=fixture_from_source@object_trajectory(clip,frames)
    cup_mesh=common/"runs/shared-time-20261117/bimanual/assets/object_models_eval/obj_000008.glb"
    center=(fixture_from_source@before)[:,:3,3].mean(0)
    # render_multicontact uses registered support centers to frame the cameras.
    # This marker is below the floor and does not model a table or any contact.
    fixture_anchor=[*center[:2],-.2]
    geometry=dict(objects={"mug":{"mesh":str(cup_mesh),"mass_kg":.1}},
                  supports={"camera_anchor":{"center":fixture_anchor,"half_extents":[.001,.001]}},
                  render_target_height_m=float(center[2]+.2))
    times=np.floor(np.arange(1,len(frames)+1)*250/30)/250
    result={"scope":"kinematics only, fixed base and torso, right R1 arm, no object dynamics",
            "fixture_from_source":fixture_from_source.tolist()}
    for name,pad,grip in (("before",before,opening_before),("after",after,opening_after)):
        d=out/name
        d.mkdir(parents=True,exist_ok=True)
        pad=fixture_from_source @ pad
        q,fk=solve(_build_scene(planar_base=True),q_seed,pad,grip)
        np.savez_compressed(d/"paired_targets.npz",src_frames=frames,video_fps=30.,
                            T_world_pad=pad,T_world_object=cup,object_ids=np.full(len(frames),"mug"),grip=grip)
        np.savez_compressed(d/"multicontact_trace.npz",source_frames=frames,source_time_frames=frames.astype(float),
                            playback_fps=30.,sim_time_s=times,actual_pad=fk,q_actual=q,actual_object=cup)
        (d/"geometry.json").write_text(json.dumps(geometry,indent=2)+"\n")
        result[name]=symmetric_stats(pad,fk)
        print(name,result[name],flush=True)
    (out/"fk_comparison.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    for arg in ("inputs","clip","out"):
        cli.add_argument(arg,type=Path)
    main(**vars(cli.parse_args()))
