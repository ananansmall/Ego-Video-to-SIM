"""Assemble one R1 attempt from the registered source flask, wrist and support anchors.

The pad/object construction lives in the shared pair-construction module
(examples/egoexplore/video_to_r1/pair_construction.py) since the round2
divergence forensics: carry orientation composes the grasp base (the pure
relative rotvec left a constant ~168 deg error), the approach orientation is
no longer the identity, and the carried pad/object follow the observed flask
trajectory (SAM3 mask + RAS depth back-projection) instead of riding the
EF3R wrist displacement.
"""
import json,os,shutil,sys
from pathlib import Path
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"video_to_r1"))
from pair_construction import fixed_pad_object_track, ramp, smooth_wrist_track

r=Path("examples/egoexplore/ep4/runs/source-small-flask-20261117")
# EP4_PAIR_OUT redirects the output for verification rebuilds; the default
# stays the historical source_pair location and must never be overwritten.
out=Path(os.environ.get("EP4_PAIR_OUT") or r/"r1_parent/source_pair")
out.mkdir(parents=True,exist_ok=True)
w=np.load(r/"tracking/source_right_wrist_ras_metric.npz",allow_pickle=False)
m=np.load(r/"masks/sam3_tracker_point_track/small_flask_point_track.npz",allow_pickle=False)
frame=m["source_frame"]
ids=w["source_frames"][w["valid"]]
known_pad=w["T_world_pad_retarget"][w["valid"]]
raw_p,raw_R=smooth_wrist_track(ids,known_pad,frame)
tt=(frame-frame[0])/29.970029970
oid="ep4_small_source_flask"; desk="source_black_bench"
asset=r/"asset/registered"
placed=np.load(asset/"placed_asset.npz",allow_pickle=False)
init=placed["T_world_flask"]; units=float(placed["ras_units_per_meter"])
finish=np.load(r/"tracking/release_seed/release_asset_pose.npz",allow_pickle=False)
release=int(finish["source_frame"])
land=finish["T_world_flask"]
assert float(finish["silhouette_iou"])>=.6 and release in frame
times=dict(zip(frame,tt))
mask_box=m["bbox_xyxy"]
obs=m["observed"]
w_i={f:i for i,f in enumerate(w["source_frames"])}
pick_pool=[]
for i,f in enumerate(frame):
    j=w_i.get(f)
    if j is None or not w["valid"][j] or w["filled"][j] or not obs[i] or tt[i]>.9:
        continue
    b=mask_box[i]
    diag=np.linalg.norm(b[2:]-b[:2])
    fingers=w["uv_px"][j,[4,8]]
    delta=np.linalg.norm(fingers.mean(0)-(b[2:]+b[:2])/2)/diag
    q=w["world_joints"][j]
    pinch=np.linalg.norm(q[4]-q[8])
    pick_pool.append((float(delta+3*pinch),i,float(delta),float(pinch)))
assert pick_pool
_,pick,pick2d,pinch=min(pick_pool)
assert pick2d<.5
pick_t=tt[pick]
drop_t=times[release]
mesh=trimesh.load(asset/"small_flask_textured_metric.glb",force="mesh",process=False)
height=float(mesh.bounds[1,2])
neck_height=.77*height
loc=mesh.vertices[np.abs(mesh.vertices[:,2]-neck_height)<.006]
assert len(loc)>5
neck_span=float(np.ptp(loc[:,1]))
hold_q=float(np.clip(neck_span/2-.003,.001,.042))
hold0=init.copy()
hold0[2,3]+=neck_height
lower=land.copy()
lower[2,3]+=neck_height
RUPM=0.5894632847209771  # ras_units_per_meter: metres = RAS units / RUPM
RAS_DEPTH=r.parent/"ep4-ras-05a6120-20261117-0954-stage3-recovery/ras/depth"
RAS_KF_FRAMES=np.array([0,77,155,233,310,388,466,543,621,699,777,854])
def observed_centroid_track():
    """Visible-surface centroid of the flask in world metres per frame.

    SAM3 mask pixels back-projected through the RAS depth of the same source
    frame (independent of the hand).  Only the RAS depth keyframes inside the
    window carry observations; all other frames stay NaN and are interpolated
    by the shared track builder.
    """
    import cv2
    cam=np.load(r/"camera/dense/camera_poses_ras.npz",allow_pickle=False)
    K=cam["intrinsic"].astype(float); w2c=cam["w2c"].astype(float)
    cam_i={int(f):i for i,f in enumerate(cam["source_frames"].astype(int))}
    iK=np.linalg.inv(K)
    track=np.full((len(frame),3),np.nan)
    for i,f in enumerate(frame):
        kf=np.flatnonzero(RAS_KF_FRAMES==f)
        if not len(kf):
            continue
        dp=cv2.imread(str(RAS_DEPTH/f"{int(kf[0])}.png"),cv2.IMREAD_UNCHANGED).astype(float)
        j=cam_i.get(int(f))
        if j is None:
            continue
        mk=m["masks"][i].astype(bool)
        if not mk.any():
            continue
        ys,xs=np.nonzero(mk)
        d_m=dp[ys,xs]/1000./RUPM
        rays=np.c_[xs,ys,np.ones(len(xs))]@iK.T
        Xc_ras=rays*(d_m*RUPM)[:,None]
        R,t=w2c[j,:3,:3],w2c[j,:3,3]
        Xw=(Xc_ras-t)@R/RUPM
        track[i]=np.median(Xw,axis=0)
    return track
observed=observed_centroid_track()
mesh_centroid=np.asarray(mesh.centroid,float)
release_i=int(np.flatnonzero(frame==release)[0])
pad,reference=fixed_pad_object_track(
    frame,tt,pick,release_i,pick_t,drop_t,raw_p,raw_R,hold0,lower,init,land,
    observed,mesh_centroid)
obs_anchor=[int(frame[k]) for k in np.flatnonzero(np.isfinite(observed).all(1))]
print(json.dumps({"observed_centroid_source_frames":obs_anchor,
                  "carry_anchor":"observed flask mask+RAS depth; pad contact-anchored through pick-time grasp-relative pose"},indent=2))
state=np.select([tt<pick_t-.14,tt<pick_t+.1,tt<drop_t],[0,1,2],default=3).astype(int)
jaw=.045+(.0+hold_q-.045)*ramp((tt-pick_t+.14)/.24)
jaw[frame>=release]=.045
bounds=np.array(json.loads((r.parent/"ras-native-r1-20261117/scene_preflight/geometry_evidence.json").read_text())["tabletop_bounds_xy"])/units
base=np.zeros((len(frame),3))
base[:,0]=min(bounds[0,0]-.25,init[0,3]-.49)
base[:,1]=init[1,3]-.08
np.savez_compressed(out/"paired_targets.npz",src_frames=frame,video_fps=29.970029970,grip_states=state,
                   grip=np.repeat(jaw[:,None],2,axis=1),T_world_pad=pad,T_world_object=reference,
                   object_ids=np.full(len(frame),oid),support_ids=np.full(len(frame),desk),
                   base_reference_se2=base,source_wrist_observed=np.isin(frame,w["source_frames"][w["valid"]&~w["filled"]]))
for name in ("small_flask_support_collider.obj","small_flask_textured_metric.glb"):
    shutil.copy2(asset/name,out/name)
orig=r.parent/"ep4-ras-05a6120-20261117-0954-stage3-recovery/ras/final_scene.glb"
geom=dict(objects={oid:dict(mesh="small_flask_textured_metric.glb",collision_mesh="small_flask_support_collider.obj",mass_kg=.04)},
          supports={desk:dict(center=[*bounds.mean(1),float(init[2,3])],half_extents=(np.diff(bounds,axis=1).ravel()/2).tolist(),yaw=0.)},
          base_reference_xy_tolerance_m=.12,base_reference_yaw_tolerance_deg=30.,
          native_scene_glb=str(orig.resolve()),native_scene_sha256="8599aabf1f7fefee2e38ff5976a702c25f7aee1ffda324cddbab7b69b4ec8617",
          ras_units_per_meter=units,scope="source-derived endpoint poses and observed right wrist; inferred in-hand object and wrist gap rows; local physical bench, no fluid/left hand")
(out/"geometry.json").write_text(json.dumps(geom,indent=2)+"\n")
manifest=dict(pick_source_anchor=int(frame[pick]),grasp_center_offset_neck_m=neck_height,measured_neck_span_m=neck_span,
             grip_close_joint_target_m=hold_q,pick_relative_mask_distance=pick2d,pick_source_hand_pinch_m=pinch,
             independently_observed_release_source_frame=release,release_anchor_iou=float(finish["silhouette_iou"]),
             source_lo_hi=[int(frame[0]),int(frame[-1])],scope=geom["scope"],
             source_wrist_gaps="linear/SO3 interpolation over source right-wrist data; inferred rows kept separately",
             observed_object_centroid_source_frames=obs_anchor,
             construction_fixes="grasp-base orientation composed into carry/approach (was pure relative rotvec, ~168 deg bias); carried pad/object anchored to observed flask mask+RAS depth track through the pick-time grasp-relative pose (was pad@solve(hold0,init) riding the EF3R wrist displacement)",
             physics="dynamic flask with calibrated support; R1 is driven by plan, never attach or set dynamic actor pose after spawn")
(out/"source_pair_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps(manifest,indent=2))

