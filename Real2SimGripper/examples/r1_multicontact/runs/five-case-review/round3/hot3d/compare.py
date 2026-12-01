"""Paired hand and R1 commanded-pad metrics with a fixed public retarget and no pose/scale fitting."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[5]
sys.path.insert(0,str(ROOT/"scripts"))
from large_range_track import mano_gripper_pose, FINGER_ORIGIN_X, GRIP_INNER_A, GRIP_INNER_K


def transform(T,points):
    return np.einsum("fij,fskj->fski",T[:,:3,:3],points) + T[:,None,None,:3,3]


def project(K,points):
    hom = np.einsum("fij,fsnj->fsni",K,points)
    return np.divide(hom[...,:2],hom[...,2:],out=np.full_like(hom[...,:2],np.nan),where=hom[...,2:]>1.e-8)


def make_targets(joints,valid):
    N,S=valid.shape
    links = np.full((N,S,4,4),np.nan)
    grip = np.full((N,S),np.nan)
    for f,s in np.argwhere(valid):
        wrist,thumb,index=joints[f,s,[0,4,8]]
        p,R,q=mano_gripper_pose(wrist,thumb,index,side=("left","right")[s])
        np.testing.assert_allclose(np.linalg.det(R),1.,atol=1.e-5)
        links[f,s]=np.eye(4)
        links[f,s,:3,:3],links[f,s,:3,3],grip[f,s]=R,p,q
    pad=links.copy()
    pad[:,:,:3,3]+=pad[:,:,:3,0]*FINGER_ORIGIN_X
    return links,pad,grip


def indicators(mask):
    indices=np.flatnonzero(mask)
    return None if not len(indices) else int(indices[0])


def stats(x):
    x=np.asarray(x)
    x=x[np.isfinite(x)]
    return dict(n=len(x),median=float(np.median(x)),p95=float(np.quantile(x,.95)),max=float(x.max())) if len(x) else dict(n=0)


def main():
    c=np.load(OUT/"calibration_gt.npz")
    m=json.loads((OUT/"model_contract.json").read_text())
    src=c["src_frames"]
    assert np.array_equal(src,m["source_frame_indices"])
    c2w=c["upright_cam_to_world"]
    gt=transform(np.linalg.inv(c2w),c["gt_world"])
    pred=np.asarray(np.load(OUT/"ef3r/hands/joint_xyz_cam.npy"),float)
    valid=np.load(OUT/"ef3r/hands/valid.npy").astype(bool)
    assert valid.shape==(150,2) and pred.shape==gt.shape==(150,2,21,3)
    pred[~valid]=np.nan
    assert np.isfinite(pred[valid]).all()
    gvalid=np.ones_like(valid)
    high=np.isin(src,m["high_frame_indices"])
    globe=np.isin(src,m["global_frame_indices"])
    K=c["K"]
    uv=project(K,gt)
    puv=project(K,pred)
    in_view=np.isfinite(uv).all(-1)&(uv>=0).all(-1)&(uv<512).all(-1)
    obs=(c["gt_visibility"]>0)&in_view.any(-1)
    matched=valid&obs
    gl,gp,gq=make_targets(gt,gvalid)
    pl,pp,pq=make_targets(pred,valid)
    gw=c2w[:,None]@gp
    pw=c2w[:,None]@pp
    learned=np.load(OUT/"ef3r/camera/traj_c2w.npy").astype(float)
    learned_aligned=c2w[0]@np.linalg.inv(learned[0])@learned
    free=learned_aligned[:,None]@pp
    np.testing.assert_allclose(transform(c2w,gt),c["gt_world"],atol=1e-8)
    ident=json.loads((OUT/"source_identity.json").read_text())
    raw=np.load(ident["archived_gt"])
    for s,side in enumerate(("left","right")):
        np.testing.assert_allclose((c2w[:,None]@gl)[:,s],raw["T_world_pad_native_"+side],atol=2e-6)
        np.testing.assert_allclose(gq[:,s],raw["grip_native_"+side][:,0],atol=1e-6)
    def mm(x):
        return np.linalg.norm(x,axis=-1)*1000
    errors=mm(pred-gt)
    rel=mm((pred-pred[:,:,[0]])-(gt-gt[:,:,[0]]))
    per_joint_px=np.linalg.norm(puv-uv,axis=-1)
    ge=project(K,gp[:,:,None,:3,3])[:,:,0]
    pe=project(K,pp[:,:,None,:3,3])[:,:,0]
    ori=np.full_like(pq,np.nan)
    RR=pp[valid][:,:3,:3] @ gp[valid][:,:3,:3].transpose(0,2,1)
    ori[valid]=np.rad2deg(Rotation.from_matrix(RR).magnitude())
    human_gap_gt=mm(gt[:,:,4]-gt[:,:,8])
    human_gap_pred=mm(pred[:,:,4]-pred[:,:,8])
    e=dict(wrist_mm=errors[:,:,0],wrist_depth_signed_mm=(pred[:,:,0,2]-gt[:,:,0,2])*1000,
        thumb_mm=errors[:,:,4],index_mm=errors[:,:,8],mpjpe_mm=errors.mean(-1),root_relative_mpjpe_mm=rel.mean(-1),
        wrist_reproj_px=per_joint_px[:,:,0],mean_joint_reproj_px=per_joint_px.mean(-1),human_gap_error_mm=np.abs(human_gap_pred-human_gap_gt),
        r1_pad_mm=mm(gw[:,:,:3,3]-pw[:,:,:3,3]),r1_rotation_deg=ori,r1_reproj_px=np.linalg.norm(ge-pe,axis=-1),
        r1_joint_q_error_mm=np.abs(gq-pq)*1000,r1_inner_gap_error_mm=np.abs(gq-pq)*1000*GRIP_INNER_K,
        predicted_egomotion_r1_pad_mm=mm(gw[:,:,:3,3]-free[:,:,:3,3]))
    shape=dict(gt_visibility=c["gt_visibility"],gt_in_frame_joints=in_view.sum(-1),model_valid=valid,gt_any_visible=obs,
        matched_visible=matched,gt_human_gap_mm=human_gap_gt,ef_human_gap_mm=human_gap_pred,
        gt_command_inner_gap_mm=(GRIP_INNER_A+GRIP_INNER_K*gq)*1000,ef_command_inner_gap_mm=(GRIP_INNER_A+GRIP_INNER_K*pq)*1000)
    for label,joints,pad in (("gt",gt,gw),("ef",pred,pw)):
        for i,axis in enumerate("xyz"):
            shape[f"{label}_wrist_cam_{axis}_m"]=joints[:,:,0,i]
            shape[f"{label}_r1_pad_world_{axis}_m"]=pad[:,:,i,3]
    cols=dict(**shape,**e)
    data=[]
    for f in src:
        for s,name in enumerate(("left","right")):
            row=dict(source_frame=f,timestamp_ns=c["source_timestamp_ns"][f],source_time_s=(c["source_timestamp_ns"][f]-c["source_timestamp_ns"][0])*1e-9,
                side=name,ef3r_high_frame=bool(high[f]),ef3r_global_frame=bool(globe[f]))
            for key,val in cols.items():
                x=val[f,s]
                row[key]=x.item() if np.isfinite(x) else ""
            data.append(row)
    with (OUT/"per_frame.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    report={}
    for s,side in enumerate(("left","right")):
        masks=dict(pred_valid=valid[:,s],visible_matched=matched[:,s],visible_matched_high=matched[:,s]&high,
                   visible_matched_nonhigh=matched[:,s]&~high)
        report[side]=dict(gt_annotated=150,gt_any_visible=int(obs[:,s].sum()),model_valid=int(valid[:,s].sum()),
            visible_matched=int(matched[:,s].sum()),visible_matched_high=int((matched[:,s]&high).sum()),
            when_gt_visible_model_missing=np.flatnonzero(obs[:,s]&~valid[:,s]).tolist(),
            when_gt_hidden_model_valid=np.flatnonzero(~obs[:,s]&valid[:,s]).tolist(),
            metrics={name:{k:stats(v[mask,s]) for k,v in e.items()} for name,mask in masks.items()},
            first_visible_wrist_over_20mm=indicators(matched[:,s]&(e["wrist_mm"][:,s]>20)),
            first_visible_pad_over_20mm=indicators(matched[:,s]&(e["r1_pad_mm"][:,s]>20)),
            first_visible_rot_over_15deg=indicators(matched[:,s]&(ori[:,s]>15)),
            first_visible_gap_over_10mm=indicators(matched[:,s]&(e["r1_inner_gap_error_mm"][:,s]>10)))
    odom=learned_aligned[:,:3,3]-c2w[:,:3,3]
    report["camera_odometry"]=dict(first_frame_gauge_only=True,translation_mm=stats(mm(odom)),rotation_deg=stats(np.rad2deg(
        Rotation.from_matrix(learned_aligned[:,:3,:3]@c2w[:,:3,:3].transpose(0,2,1)).magnitude())))
    report["nominal_fps"]=30
    report["total_source_frames"]=150
    report["unique_model_high_frames"]=int(high.sum())
    report["metric_frame"]="Known calibrated camera poses used equally for both inputs. Camera-space and world-space position norms are identical."
    report["retarget_sha256"]=hashlib.sha256((ROOT/"scripts/large_range_track.py").read_bytes()).hexdigest()
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(OUT/"matched_stage0.npz",src_frames=src,source_timestamp_ns=c["source_timestamp_ns"],K=K,
        gt_joints_cam=gt,ef3r_joints_cam=pred,gt_link_cam=gl,ef3r_link_cam=pl,gt_pad_world=gw,ef3r_pad_world=pw,
        ef3r_odom_pad_world=free,gt_q=gq,ef3r_q=pq,gt_joint_uv=uv,ef3r_joint_uv=puv,valid=valid,
        gt_visibility=c["gt_visibility"],gt_visible=obs,matched=matched,high_frame=high,
        gt_pad_uv=ge,ef3r_pad_uv=pe,pad_error_mm=e["r1_pad_mm"],rot_error_deg=ori)
    print("Verified both archived retargets, meters, rigid transforms and 300 frame/side records.")

if __name__=="__main__":
    main()
