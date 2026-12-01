"""Fit tracker mount, world alignment and metric scale to held-out RAS cameras."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def fit(tracker_rotation, tracker_xyz, camera_rotation, camera_xyz, train):
    def angular_error(params):
        W,H=Rotation.from_rotvec(params.reshape(2,3)).as_matrix()
        pred=W@tracker_rotation@H
        return Rotation.from_matrix(pred@np.swapaxes(camera_rotation,-2,-1)).as_rotvec()

    align=Rotation.from_euler("x",90,degrees=True).as_matrix()
    rotations=[]
    for yaw in np.arange(-180,180,45):
        W=Rotation.from_euler("z",yaw,degrees=True).as_matrix()@align
        H=Rotation.from_matrix(np.swapaxes(tracker_rotation[train],-2,-1)@W.T@camera_rotation[train]).mean()
        p0=np.r_[Rotation.from_matrix(W).as_rotvec(),H.as_rotvec()]
        sol=least_squares(lambda p: angular_error(p)[train].ravel(),p0,loss="soft_l1",f_scale=.05)
        rotations.append(sol)
    good=min(rotations,key=lambda p:p.cost)
    W,H=Rotation.from_rotvec(good.x.reshape(2,3)).as_matrix()
    angular=np.linalg.norm(angular_error(good.x),axis=1)
    B=np.concatenate((np.einsum("ij,nj->ni",W,tracker_xyz)[:,:,None],
                      W@tracker_rotation,np.repeat(np.eye(3)[None],len(tracker_xyz),axis=0)),axis=2)
    residual=lambda p: np.einsum("nij,j->ni",B,p)-camera_xyz
    initial=np.linalg.lstsq(B[train].reshape(-1,7),camera_xyz[train].ravel(),rcond=None)[0]
    center=least_squares(lambda p: residual(p)[train].ravel(),initial,loss="soft_l1",f_scale=.02)
    scale, lever, translate=center.x[0],center.x[1:4],center.x[4:]
    return scale,W,H,lever,translate,np.linalg.norm(residual(center.x),axis=1),np.degrees(angular)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cameras","alignment","tracker","calibration","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--camera-already-aligned",action="store_true")
    args=p.parse_args()
    sensor=np.load(args.tracker,allow_pickle=False)
    role=list(sensor["tracker_roles"]).index("camera")
    tracker_frame=sensor["video_frame_index"]
    track_R=sensor["tracker_rotation"][:,role].astype(float)
    track_xyz=sensor["tracker_position"][:,role].astype(float)
    native=json.loads(args.alignment.read_text())
    calib=json.loads(args.calibration.read_text())
    with np.load(args.cameras,allow_pickle=False) as data:
        frames=data["source_frames"].astype(int)
        camera=data["w2c"].copy().astype(float)
    A=np.array(native["R"]); t0=np.array(native["t"])
    if not args.camera_already_aligned:
        camera[:,:3,:3]=camera[:,:3,:3]@A.T
        camera[:,:3,3]-=camera[:,:3,:3]@t0
    match=np.array([np.argmin(abs(tracker_frame-F)) for F in frames])
    selected=(abs(tracker_frame[match]-frames)<=1)&sensor["tracker_valid"][match,role]
    frames,camera,match=frames[selected],camera[selected],match[selected]
    RC=np.swapaxes(camera[:,:3,:3],-2,-1)
    c=-np.einsum("nij,nj->ni",RC,camera[:,:3,3])
    train=np.flatnonzero(np.arange(len(match))%4!=0)
    test=np.setdiff1d(np.arange(len(match)),train)
    reports=[]
    for inverse in (False,True):
        T=track_R[match]
        if inverse:
            T=T.transpose(0,2,1)
        scale,W,H,L,t,dp,dR=fit(T,track_xyz[match],RC,c,train)
        up=W@np.array([0.,1.,0.])
        y0=calib["global_coordinate_convention"]["ground_y_m"]
        ground=scale*W@np.array([0.,y0,0.])+t
        report=dict(transpose_tracker_rotation=inverse,heldout_frames=frames[test].tolist(),
                    scale_ras_per_meter=float(scale),heldout_center_p95_ras=float(np.quantile(dp[test],.95)),
                    heldout_center_p95_mm=None if scale<=0 else float(np.quantile(dp[test],.95)*1000/scale),
                    heldout_orientation_p95_deg=float(np.quantile(dR[test],.95)),
                    per_frame_center_err_ras=dp.tolist(),per_frame_angle_err_deg=dR.tolist(),
                    tracker_mount_offset_m=None if scale<=0 else (L/scale).tolist(),
                    raw_tracker_world_y_axis_ras=up.tolist(),known_ground_origin_ras=ground.tolist(),
                    tracker_world_to_ras_rotation=W.tolist(),tracker_camera_to_camera_rotation=H.tolist(),
                    ras_translation=t.tolist())
        reports.append(report)
        print(json.dumps({k:v for k,v in report.items() if not k.startswith("per_frame")}),flush=True)
    args.out.write_text(json.dumps(dict(scope="estimates and held-out errors; do not consume failed fits",
                                        source_frames=frames.tolist(),tracker_video_frames=tracker_frame[match].tolist(),
                                        test_rows=test.tolist(),hypotheses=reports),indent=2)+"\n")

if __name__=="__main__":
    main()

