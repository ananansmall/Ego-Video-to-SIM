"""Compare common R1 retarget from the documented hand inputs, with no simulated IK."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path.cwd() / "scripts"))
from large_range_track import FINGER_ORIGIN_X, GRIP_INNER_K, mano_gripper_pose

ref, vi, contact, out, geometry = map(Path, sys.argv[1:])
base = np.load(ref/"calibration_gt.npz",allow_pickle=False)
v = np.load(vi/"prediction.npz",allow_pickle=False)
c = np.load(contact/"contact_candidates.npz",allow_pickle=False)
src = base["src_frames"]
np.testing.assert_array_equal(src,v["source_frame_ids"])
np.testing.assert_array_equal(src,c["source_frames"])
w2c = np.linalg.inv(base["upright_cam_to_world"])
gt = np.einsum("fij,fhkj->fhki", w2c[:,:3,:3], base["gt_world"]) + w2c[:,None,None,:3,3]
ef = np.load(ref/"ef3r/hands/joint_xyz_cam.npy",allow_pickle=False)
order = json.loads((ref/"source_identity.json").read_text())["ordered_mano_raw_indices"]
vidi = v["joints3d"][:,:,order]
uvz = np.einsum("fij,fhkj->fhki", base["K"], gt)
uv = uvz[...,:2]/uvz[...,2:]
in_view = ((uv>=0)&(uv<512)).all(axis=-1)&(uvz[...,2]>0)
visible = (base["gt_visibility"]>0)&in_view.any(axis=-1)
usable = visible & np.load(ref/"ef3r/hands/valid.npy",allow_pickle=False) & v["valid"]
side_order = ("left","right")


def retarget(joints):
    p = np.full((len(src),2,3), np.nan)
    R = np.full((len(src),2,3,3), np.nan)
    q = np.full((len(src),2), np.nan)
    for f,s in np.argwhere(usable):
        link, rot, q[f,s] = mano_gripper_pose(*joints[f,s,[0,4,8]], side=side_order[s])
        p[f,s] = link + rot[:,0]*FINGER_ORIGIN_X
        R[f,s] = rot
    np.testing.assert_allclose(np.linalg.det(R[usable]),1,atol=1e-5)
    return p,R,q

pg,rg,qg = retarget(gt)
result = {}
columns = ["source_frame","side","input","ef_contact_candidate","r1_pad_pos_mm","r1_pad_angle_deg","r1_inner_gap_mm","r1_approach_axis_deg","r1_closing_axis_unsigned_deg","r1_roll_symmetric_angle_deg"]
rows=[]
for method,data in (("EgoFound3R",ef),("ViDiHand2",vidi)):
    p,R,q = retarget(data)
    angle = np.full(usable.shape, np.nan)
    angle[usable] = np.rad2deg(Rotation.from_matrix(R[usable]@rg[usable].transpose(0,2,1)).magnitude())
    symmetric = angle.copy()
    rolled = R[usable] @ np.diag([1,-1,-1])
    symmetric[usable] = np.minimum(symmetric[usable], np.rad2deg(
        Rotation.from_matrix(rolled@rg[usable].transpose(0,2,1)).magnitude()))
    dot = lambda axis: np.sum(R[...,axis]*rg[...,axis],axis=-1)
    approach = np.rad2deg(np.arccos(np.clip(dot(0),-1,1)))
    closing = np.rad2deg(np.arccos(np.clip(np.abs(dot(1)),0,1)))
    errors = dict(r1_pad_pos_mm=np.linalg.norm(p-pg,axis=-1)*1000,
                  r1_pad_angle_deg=angle,r1_inner_gap_mm=np.abs(q-qg)*1000*GRIP_INNER_K,
                  r1_approach_axis_deg=approach,r1_closing_axis_unsigned_deg=closing,
                  r1_roll_symmetric_angle_deg=symmetric)
    result[method]={}
    for side,name in enumerate(side_order):
        mask = usable[:,side]
        masks = {"all_common":mask, "ef_contact_candidate":mask&c["candidate"][:,side],
                 "F85_F89":mask&(src>=85)&(src<=89)}
        result[method][name] = {name: {"n":int(m.sum()), **{
           k: np.round(np.percentile(e[m,side],[50,95]),3).tolist() for k,e in errors.items()}}
           for name,m in masks.items() if m.any()}
    for f,s in np.argwhere(usable):
        rows.append([src[f],side_order[s],method,int(c["candidate"][f,s]),
                     *(x[f,s] for x in errors.values())])
with (out/"stage0_per_frame.csv").open("w",newline="") as f:
    w=csv.writer(f); w.writerow(columns); w.writerows(rows)
with geometry.open() as f:
    prox=list(csv.DictReader(f))
matches=[]
for r in prox:
   i=int(np.searchsorted(src,int(r["frame"])))
   assert src[i]==int(r["frame"]) and base["source_timestamp_ns"][i]==int(r["timestamp_ns"])
   matches.append(i)
result["stage1_geometry_reference"] = {
    "note":"Independent MANO mesh to object mesh sampled proximity proxy, not force-based contact; audited frames only.",
    "frames":[int(src[i]) for i in matches],
    **{side: {"mesh_proximity_le_5mm":int(sum(float(r[side+"_distance_m"])<=.005 for r in prox)),
              "ef_contact_candidate_on_same_frames":int(c["candidate"][matches,s].sum())}
       for s,side in enumerate(side_order)}
}
(out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
