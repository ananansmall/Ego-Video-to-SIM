"""Build a depth-calibrated HOI4D table trial from anchored source observations."""
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation,Slerp
from scipy.ndimage import median_filter

out=Path(__file__).resolve().parent
root=out.parents[4]
common=root/"examples/r1_multicontact"
sys.path[:0]=[str(common),str(root/"scripts")]
from hand_landmark_retarget import anatomical_wrist,apply_hand_prior
from large_range_track import mano_gripper_pose,GRIP_INNER_A,FINGER_ORIGIN_X,grasp_width_for_object
audit=out.parent/"source_audit"
measurement=json.loads((audit/"carton_dims_probe.json").read_text())
hands=np.load(audit/"metric_hawor_hand.npz",allow_pickle=False)
rows=np.arange(31,187)
N=len(rows)
valid=hands["valid"]
landmarks=hands["joints_fixture_world_m"]
J=landmarks[rows].copy()
for coord in range(3):
    for joint in range(21):
        data=landmarks[:,joint,coord]
        J[:,joint,coord]=np.interp(rows,np.flatnonzero(valid),data[valid])
p0,R0,j0=zip(*(mano_gripper_pose(points[0],points[4],points[8]) for points in J))
P=np.tile(np.eye(4),(N,1,1))
P[:,:3,:3]=R0
P[:,:3,3]=np.asarray(p0)+np.asarray(R0)[:,:,0]*FINGER_ORIGIN_X
observed=P[:,:3,3].copy()
observed=median_filter(observed,size=(5,1),mode="nearest")
start=measurement["start"]
end=measurement["first_placement"]
h=measurement["table_height_m"]
dims=np.r_[start["footprint_xy_m"],start["height_m"]]
orig_pos=np.r_[start["center_xy_m"],h+dims[2]*.5]
goal_pos=np.r_[end["center_xy_m"],h+dims[2]*.5]
orig_yaw,goal_yaw=np.radians([start["yaw_deg"],end["yaw_deg"]])
carry=np.clip((rows-56)/(174-56),0.,1.)
a,b=np.searchsorted(rows,[56,174])
d0=observed[a]
d1=observed[b]
carry_path=observed+((1-carry)[:,None]*(orig_pos-d0)+carry[:,None]*(goal_pos-d1))
carry_path[:,2]=np.maximum(carry_path[:,2],orig_pos[2])
carry_path[:a]=orig_pos
carry_path[b:]=goal_pos
carry_path[a]=orig_pos
carry_path[b]=goal_pos
yaw=orig_yaw+(goal_yaw-orig_yaw)*carry
obj=np.tile(np.eye(4),(N,1,1))
obj[:,:3,3]=carry_path
obj[:,:3,:3]=Rotation.from_euler("z",yaw).as_matrix()
holder=carry_path.copy()
holder[:,2]+=.027
P[:,:3,3]=observed
alpha=np.clip((rows-42)/14.,0.,1.)
P[:,:3,3]=(1-alpha)[:,None]*P[:,:3,3]+alpha[:,None]*holder
post=np.clip((rows-181)/6.,0.,1.)
P[:,:3,3]+=post[:,None]*np.array([0.,-.075,.025])
face_basis=np.stack((-np.sin(yaw),np.cos(yaw),np.zeros(N)),axis=1)
jaw_basis=np.stack((np.cos(yaw),np.sin(yaw),np.zeros(N)),axis=1)
basis=np.stack((face_basis,jaw_basis,np.cross(face_basis,jaw_basis)),axis=-1)
basis=basis@Rotation.from_euler("y",-20.,degrees=True).as_matrix()
# Align outside the carton, then advance along the reachable pad x-axis.
pre=holder[a]-.075*basis[a,:,0]
blend=np.clip((rows-31)/10.,0.,1.)[:,None]
p_align=(1.-blend)*observed+blend*pre
u=np.clip((rows-43)/10.,0.,1.)[:,None]
approach=(1.-u)*p_align+u*holder[a]
P[rows<56,:3,3]=approach[rows<56]

grip=np.full((N,2),.045)
close=np.clip((rows-53)/6.,0.,1.)
internal_width=dims[0]
hold=grasp_width_for_object(internal_width)
grip=(1-close)[:,None]*grip+close[:,None]*hold
grip[rows>=175]=.044
states=np.where(rows<52,0,np.where(rows<175,1,2))
valid_rows=valid[rows]
anatomical,valid_a=anatomical_wrist(J[:,0],J[:,9],J[:,2])
cal=(rows>=32)&(rows<=40)&valid_a
mount=Rotation.from_matrix(anatomical[cal].transpose(0,2,1)@P[cal,:3,:3]).mean().as_matrix()
prior,prior_grip,info=apply_hand_prior(P,grip,J[:,0],J[:,9],J[:,2],J[:,4],J[:,8],
                                      mount,GRIP_INNER_A,[[0,.05],[0,.05]],
                                      (rows<=49)&valid_rows,(rows<=48)&valid_rows)
# A 6 mm geometric opening margin keeps the approach clear of the same carton.
prior_grip[rows<=48]=np.maximum(prior_grip[rows<=48],(internal_width+.006-GRIP_INNER_A)*.5)
# Both cases continuously join the observed-object grasp axis at engagement.
join=np.clip((rows-32)/11.,0.,1.)
join=join*join*(3-2*join)
for B in (P,prior):
    for i in range(N):
        B[i,:3,:3]=Slerp([0,1],Rotation.from_matrix([B[i,:3,:3],basis[i]]))([join[i]]).as_matrix()[0]
# Fingertip distance initializes the jaw in free space. Approach needs the
# already verified geometric opening before the pad starts inserting at F43.
release_to_clearance=np.clip((rows-36)/6.,0.,1.)[:,None]
prior_grip=(1-release_to_clearance)*prior_grip+release_to_clearance*grip

mesh=out/"carton_collision.obj"
trimesh.creation.box(extents=dims).export(mesh)
with np.load(common/"runs/progressive-body-20261117/headset-protected/multicontact_trace.npz") as known:
    seed=list(known["arm_joint_targets"][0])
geometry={
    "objects":{"carton":{"mesh":str(mesh.resolve()),"mass_kg":.08}},
    "supports":{"table":{"center":[-.01,.475,h],"half_extents":[.375,.28]}},
    "ik_initial_arm_seed_rad":seed,"base_reference_weight":8.0,
    "base_reference_xy_tolerance_m":.23,"base_reference_yaw_tolerance_deg":25,
    "render_target_height_m":.25,
    "provenance":{"source":measurement["source_sequence"],
       "scope":"local table and carton collision proxy; interpolated hand-derived carry between source depth anchors",
       "mass_kg":"nominal simulator mass, unmeasured",
       "calibration_source_frames":[32,40],"source_contact_anchor_frames":[56,174],
       "estimated_body_extents_m":dims.tolist(),"fixture_source_depth_file":str(audit/"carton_dims_probe.json")}
}
# World-supplied base reference, yaw relative to R1 default of +y.
base=np.tile([.05,-.08,0.],(N,1))
for tag,p,g in (("before",P,grip),("after",prior,prior_grip)):
    d=out/tag
    d.mkdir(parents=True,exist_ok=True)
    (d/"geometry.json").write_text(json.dumps(geometry,indent=2)+"\n")
    np.savez_compressed(d/"paired_targets.npz",src_frames=rows,video_fps=30.,
        grip_states=states,grip=g,T_world_pad=p,T_world_object=obj,
        object_ids=np.repeat("carton",N),support_ids=np.repeat("table",N),
        base_reference_se2=base,source_wrist_observed=valid_rows)
physical={"source_frames":rows.tolist(),"anatomical_approach_frames":rows[info["orientation_rows"]].tolist(),
          "aperture_prior_frames":rows[info["opening_rows"] & (rows<42)].tolist(),"comparison_position_targets_exact":bool(np.array_equal(P[:,:3,3],prior[:,:3,3])),
          "observed_target_landmarks":int(valid_rows.sum()),"ref_carry_distance_m":float(np.linalg.norm(goal_pos-orig_pos)),
          "planned_peak_lift_m":float(carry_path[:,2].max()-orig_pos[2])}
(out/"pair_audit.json").write_text(json.dumps(physical,indent=2)+"\n")
print("Prepared both fixture pairs",physical["comparison_position_targets_exact"], flush=True)
