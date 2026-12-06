#!/usr/bin/env python3
"""Search a mirrored 0.08 m base-local station neighborhood on training frames only."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from scipy.spatial.transform import Rotation

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def p95_stats(values):
    a = np.asarray(values, float)
    return {"p50": float(np.quantile(a, .50)), "p95": float(np.quantile(a, .95)),
            "max": float(np.max(a)), "n": int(a.size)}

def pose_errors(robot, s, base_track, arm_track, selected, left, dual_selected,
                target_r, target_l, valid_l, clearance, limits):
    right_pos, right_ori, left_pos, left_ori, gaps, margins = [], [], [], [], [], []
    for k in range(len(base_track)):
        robot.set_root_pose(s.base_pose(*map(float, base_track[k])))
        q = robot.get_qpos().copy()
        q[dual_selected] = arm_track[k]
        robot.set_qpos(q)
        pr, Rr = s.bp._gripper_pad_fk(robot, "right", selected, arm_track[k][:len(selected)])
        if valid_l[k]:
            pl, Rl = s.bp._gripper_pad_fk(robot, "left", left, arm_track[k][len(selected):])
            left_pos.append(np.linalg.norm(pl-target_l[k,:3,3])*1000.)
            left_ori.append(np.degrees(np.arccos(np.clip((np.trace(target_l[k,:3,:3].T@Rl)-1.)/2.,-1.,1.))))
        right_pos.append(np.linalg.norm(pr-target_r[k,:3,3])*1000.)
        right_ori.append(np.degrees(np.arccos(np.clip((np.trace(target_r[k,:3,:3].T@Rr)-1.)/2.,-1.,1.))))
        gaps.append(float(np.min(clearance()))*1000.)
        margins.append(np.min(np.minimum(arm_track[k]-limits[:,0],limits[:,1]-arm_track[k]))*180/np.pi)
    return {
        "right_position_mm": p95_stats(right_pos),
        "right_orientation_deg": p95_stats(right_ori),
        "left_position_mm": p95_stats(left_pos),
        "left_orientation_deg": p95_stats(left_ori),
        "left_valid_rows": len(left_pos),
        "body_proxy_clearance_mm_min": float(np.min(gaps)),
        "body_proxy_negative_rows": int(np.count_nonzero(np.asarray(gaps)<0)),
        "joint_margin_deg_min": float(np.min(margins)),
        "joint_max_step_deg": float(np.degrees(np.max(np.abs(np.diff(arm_track,axis=0)),axis=1).max(initial=0.))),
        "base_max_step_mm": float(np.linalg.norm(np.diff(base_track[:,:2],axis=0),axis=1).max(initial=0.)*1000.),
    }

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--package",type=Path,required=True)
    ap.add_argument("--trace",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--train-end",type=int,default=120)
    ap.add_argument("--step-m",type=float,default=.08)
    args=ap.parse_args()
    repo=args.repo.resolve()
    package=(args.package if args.package.is_absolute() else repo/args.package).resolve()
    trace_path=(args.trace if args.trace.is_absolute() else repo/args.trace).resolve()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)

    sys.path[:0]=[str(repo/"pipeline/shared"),str(repo/"pipeline/agent3/stage0"),str(repo/"pipeline/agent3/stage2")]
    source=repo/"pipeline/agent3/stage0/stage0_render.py"
    spec=importlib.util.spec_from_file_location("hot3d_stage0_for_station_sweep",source)
    s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
    source_fn=inspect.getsource(s.solve_facing_preflight)
    old_station="    robot.set_root_pose(base_pose(*route[0]))"
    new_station="""    yaw_route = np.asarray(route, float).copy()
    forward, lateral = STATION_OFFSET
    yaw = yaw_route[:, 2]
    route = yaw_route.copy()
    route[:, 0] += np.cos(yaw)*forward - np.sin(yaw)*lateral
    route[:, 1] += np.sin(yaw)*forward + np.cos(yaw)*lateral
    robot.set_root_pose(base_pose(*route[0]))"""
    old_dir="    direction = pads[:, :2, 3] - route[:, :2]"
    new_dir="    direction = pads[:, :2, 3] - yaw_route[:, :2]"
    if source_fn.count(old_station)!=1 or source_fn.count(old_dir)!=1:
        raise RuntimeError("stage0 helper changed; refusing to patch an unexpected solver")
    exec(compile(source_fn.replace(old_station,new_station).replace(old_dir,new_dir),str(source),"exec"),s.__dict__)

    t=s.load_trace(trace_path)
    with np.load(package/"paired_targets.npz",allow_pickle=False) as z:
        pair={k:z[k] for k in z.files}
    if not np.array_equal(t["src_frames"],pair["src_frames"]):
        raise ValueError("trace and pair source frames differ")
    geometry=json.loads((package/"geometry.json").read_text())
    train_end=args.train_end
    if not 10 < train_end < len(t["src_frames"]):
        raise ValueError("train-end must leave both training and held-out frames")
    route=np.asarray(pair["base_reference_se2"],float).copy()
    convention=str(pair.get("base_yaw_convention","legacy"))
    if convention!="world":
        if convention=="r1_relative":
            route[:,:2]+=s.rg.R1_BASE_P[:2]
        yaw0=Rotation.from_quat(np.asarray(s.rg.R1_BASE_Q)[[1,2,3,0]]).as_euler("xyz")[2]
        route[:,2]+=yaw0

    scene,robot=s._build_scene()
    dummy=SimpleNamespace(geometry=package/"geometry.json",support_names=None,scene_asset_dir=None)
    _,supports=s.build_world(scene,dummy,None,None)
    arm,torso,fingers,left=s.build_joint_indices(robot)
    selected=arm+torso
    dual_selected=selected+left
    joints=robot.get_active_joints()
    limits=np.vstack([joints[i].get_limits()[0] for i in selected])
    seed=np.asarray(geometry.get("ik_initial_arm_seed_rad",np.r_[np.asarray(s.rg.R1_RIGHT_PARK,float),np.zeros(4)]),float)[:len(selected)]
    if seed.shape!=(len(selected),) or not np.isfinite(seed).all():
        raise ValueError("package IK seed mismatch")
    seed=np.clip(seed,limits[:,0],limits[:,1])
    left_limits=s.bp._limits("left")
    dual_limits=np.vstack((limits,left_limits))
    neutral=np.r_[np.asarray(s.rg.R1_RIGHT_PARK,float),np.zeros(4)]
    dual_neutral=np.r_[neutral,np.asarray(s.rg.R1_LEFT_START,float)]
    dual_seed=np.r_[seed,np.asarray(s.rg.R1_LEFT_START,float)]
    q=robot.get_qpos()
    q[selected]=neutral
    q[left]=s.rg.R1_LEFT_START
    q[fingers]=.045
    robot.set_qpos(q)

    support_geometry={
        name:{**data,**({"collision_mesh":str(package/"geometry.json" if False else package/data["collision_mesh"])}
                        if "collision_mesh" in data else {})}
        for name,data in supports.items()
    }
    left_target=np.asarray(t["T_world_pad_left"][:train_end],float)
    left_valid=np.asarray(t["left_pad_valid"][:train_end],bool)
    left_targets=[(left_target[k,:3,3],left_target[k,:3,:3]) if left_valid[k] else None
                  for k in range(train_end)]
    right_target=np.asarray(t["T_world_pad"][:train_end],float)
    candidates=[(0.,0.)]
    step=float(args.step_m)
    for f in (-step,0.,step):
        for l in (-step,0.,step):
            if (f,l)!=(0.,0.):
                candidates.append((f,l))

    results=[]
    for offset in candidates:
        s.STATION_OFFSET=offset
        q=robot.get_qpos()
        q[dual_selected]=dual_neutral
        q[fingers]=.045
        robot.set_qpos(q)
        base_track,arm_track,head_ref,clearance=s.solve_facing_preflight(
            robot,dual_selected,dual_limits,route[:train_end],right_target,
            dual_seed,dual_neutral,support_geometry,
            float(geometry.get("support_height_m",.045)),left_targets=left_targets)
        metrics=pose_errors(robot,s,base_track,arm_track,selected,left,dual_selected,
                            right_target,left_target,left_valid,clearance,dual_limits)
        metrics["local_offset_m"]={"forward":float(offset[0]),"left":float(offset[1])}
        metrics["offset_world_frame_first_xy_m"]=[
            float(base_track[0,0]-route[0,0]),float(base_track[0,1]-route[0,1])]
        metrics["torso_pitch_abs_p95_deg"]=float(np.quantile(np.abs(
            s.lrt.torso_link_pitch(arm_track[:,6:9]))*180/np.pi,.95))
        results.append(metrics)
        print(json.dumps(metrics,separators=(",",":")),flush=True)

    baseline=results[0]
    def ratios(m):
        return [
            m["right_position_mm"]["p95"]/max(baseline["right_position_mm"]["p95"],1e-6),
            m["right_orientation_deg"]["p95"]/max(baseline["right_orientation_deg"]["p95"],1e-6),
            m["left_position_mm"]["p95"]/max(baseline["left_position_mm"]["p95"],1e-6),
            m["left_orientation_deg"]["p95"]/max(baseline["left_orientation_deg"]["p95"],1e-6),
        ]
    eligible=[]
    for m in results:
        r=ratios(m)
        feasible=(m["body_proxy_negative_rows"]==0 and
                  m["joint_margin_deg_min"]>=-1e-6 and
                  m["joint_max_step_deg"]<=10.0001)
        m["relative_p95_ratios_vs_train_baseline"]=[float(x) for x in r]
        m["selection_score"]={"worst_relative_p95":float(max(r)),
                              "sum_relative_p95":float(sum(r))}
        m["feasible_on_training"]=bool(feasible)
        if feasible:
            eligible.append(m)
    if not eligible:
        raise RuntimeError("no station candidate passed nonnegative training clearance and joint continuity")
    chosen=min(eligible,key=lambda m:(m["selection_score"]["worst_relative_p95"],
                                      m["selection_score"]["sum_relative_p95"],
                                      m["joint_max_step_deg"],
                                      np.hypot(m["local_offset_m"]["forward"],m["local_offset_m"]["left"])))
    result={
        "rule":"evaluate a mirrored 3x3 base-local neighborhood using the existing station-search 0.08m grid step; reject negative body-proxy clearance or URDF/10deg continuity violations; rank by minimax of four separate hand P95 metrics normalized to the zero-offset training baseline, then sum, joint step, and smaller offset.",
        "training_frames":[int(t["src_frames"][0]),int(t["src_frames"][train_end-1])],
        "heldout_time_frames":[int(t["src_frames"][train_end]),int(t["src_frames"][-1])],
        "pair_sha256":sha(package/"paired_targets.npz"),
        "trace_sha256":sha(trace_path),
        "source_frames":int(len(t["src_frames"])),
        "valid_left_training_rows":int(left_valid.sum()),
        "candidate_grid_local_m":candidates,
        "selected":chosen,
        "baseline":baseline,
        "candidates":results,
        "note":"Training split alone selects the station; held-out frames are not used by this search. This is a temporal split from the same clip, not an external clip or generalization test."
    }
    (out/"station_selection.json").write_text(json.dumps(result,indent=2)+"\n")
    print("SELECTED",json.dumps({"local_offset_m":chosen["local_offset_m"],
                                "score":chosen["selection_score"]},indent=2))
if __name__=="__main__":
    main()
