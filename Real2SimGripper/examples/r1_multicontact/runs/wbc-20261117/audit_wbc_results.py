import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

r = Path(__file__).resolve().parent
for name in ("ep4_one_third", "ep4_pose_ori10", "ep4_pose_ori10_one_third"):
    p = r/name/"physics"
    a = np.load(p/"multicontact_trace.npz")
    m = json.loads((r/"ep4_reference3/package/geometry.json").read_text())
    f = a["source_frames"]
    step = a["physics_substeps"]
    pay = a["actual_object"][:,:3,3]
    k = int(a["release_event_indices"][0])
    idx = np.flatnonzero(a["withdrawal_clear"] & (np.arange(len(f)) > k))
    end = int(idx[0])
    tail = slice(end,None)
    loads = a["support_impulse_by_name"][0]
    min_load = float(m.get("release_support_fraction", .5))*next(iter(m["objects"].values()))["mass_kg"]*9.81*step/250
    tilt = np.rad2deg(np.arccos(np.clip(a["actual_object"][:,2,2], -1, 1)))
    d = dict(authorization_frame=int(f[k]), first_measured_open_frame=int(f[np.flatnonzero(a["measured_opening"])[0]]),
        first_confirmed_independent_frame=int(f[end]), tail_rows=len(f)-end,
        tail_seconds=float(step[tail].sum()/250),
        independent_substeps=int(a["support_only_substeps"][tail].sum()), tail_physics_substeps=int(step[tail].sum()),
        loaded_tail_rows=int((loads[tail]>=min_load[tail]).sum()), tail_bilateral_rows=int(a["bilateral"][tail].sum()),
        tail_max_drift_mm=float(np.max(np.linalg.norm(pay[tail,:2]-pay[end,:2],axis=1))*1000),
        tail_final_tilt_deg=float(tilt[-1]), tail_max_tilt_deg=float(np.max(tilt[tail])),
        held_load_before_authorization_frames=f[k-2:k+1].tolist(),
        held_impulse_before_authorization_ns=a["held_support_impulse"][k-2:k+1].tolist(),
        threshold_before_authorization_ns=min_load[k-2:k+1].tolist())
    (p/"settle_audit.json").write_text(json.dumps(d, indent=2)+"\n")
    print(name, d)

p = r/"bp14_production/physics"
a = np.load(p/"multicontact_trace.npz")
b = np.load(r/"bp14_production/package/paired_targets.npz")
idx = a["arm_joint_indices"]
q = a["q_actual"][:,idx]
assert len(idx) == 16 and bool(a["left_pad_valid"].all())
assert not a["bilateral"].any() and not a["authorized_release"].any()
assert np.ptp(q[:,10:],axis=0).max() > .01
d = dict(scope="Motion-only SAPIEN integration with both recorded bp14 targets; no manipulation fixture in reach.",
         rows=len(q), left_target_rows=int(a["left_pad_valid"].sum()),
         peak_left_joint_range_deg=float(np.rad2deg(np.ptp(q[:,10:],axis=0).max())),
         peak_right_joint_range_deg=float(np.rad2deg(np.ptp(q[:,:6],axis=0).max())),
         physical_base_travel_m=float(np.linalg.norm(np.diff(a["base_se2"][:,:2],axis=0),axis=1).sum()))
for side,ac,tar in (("left","actual_pad_left","T_world_pad_left"),("right","actual_pad","T_world_pad")):
    A, B = a[ac],b[tar]
    dp = np.linalg.norm(A[:,:3,3]-B[:,:3,3],axis=1)*1000
    dr = np.rad2deg(Rotation.from_matrix(A[:,:3,:3]@B[:,:3,:3].transpose(0,2,1)).magnitude())
    d[side] = dict(position_p95_mm=float(np.quantile(dp,.95)), angle_p95_deg=float(np.quantile(dr,.95)),
                   position_p95_mm_source_joint_feasible=float(np.quantile(dp[13:],.95)),
                   angle_p95_deg_source_joint_feasible=float(np.quantile(dr[13:],.95)))
(p/"dual_motion_audit.json").write_text(json.dumps(d, indent=2)+"\n")
print("bp14",d)
