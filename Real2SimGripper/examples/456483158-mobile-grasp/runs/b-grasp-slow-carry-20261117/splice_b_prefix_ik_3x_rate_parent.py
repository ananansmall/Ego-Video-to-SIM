#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
import numpy as np

RUN=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117")
dst=RUN/"candidate_3x_rate_parent/ik/ik_plan.npz"
src=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/candidates/B_source_local/refined_ik/ik_plan.npz")
with np.load(dst,allow_pickle=True) as z: new={k:z[k].copy() for k in z.files}
with np.load(src,allow_pickle=True) as z: old={k:z[k].copy() for k in z.files}
prefix=82
patched=[]
for key,value in new.items():
    if key in old and value.ndim>0 and old[key].ndim>0 and value.shape[0]>=prefix and old[key].shape[0]>=prefix and value.shape[1:]==old[key].shape[1:]:
        value[:prefix]=old[key][:prefix]
        patched.append(key)
np.savez_compressed(dst,**new)
with np.load(dst,allow_pickle=True) as z: final={k:z[k].copy() for k in z.files}
checks={k:bool(np.array_equal(final[k][:prefix],old[k][:prefix])) for k in patched}
if not all(checks.values()):
    raise SystemExit("Failed to preserve B IK prefix")
metrics=json.loads((RUN/"candidate_3x_rate_parent/ik/ik_metrics.json").read_text())
q=final["arm_joint_targets"]; base=final["base_se2"]; pe=final["position_error_mm"]; oe=final["orientation_error_deg"]; margin=final["joint_margin_deg"]
from scipy.spatial.transform import Rotation
metrics.update(
    position_p95_mm=float(np.quantile(pe,.95)),
    orientation_p95_deg=float(np.quantile(oe,.95)),
    min_joint_margin_deg=float(margin.min()),
    joint_limit_violation_frames=int(np.sum((margin < -1e-6).any(1))),
    frames_within_5deg_of_joint_limit=int(np.sum((margin < 5).any(1))),
    max_base_step_mm=float(np.linalg.norm(np.diff(base[:,:2],axis=0),axis=1).max(initial=0.)*1000),
    max_base_yaw_step_deg=float(np.degrees(np.abs(np.diff(np.unwrap(base[:,2]))).max(initial=0.))),
    max_joint_step_deg=float(np.degrees(np.abs(np.diff(q,axis=0)).max(initial=0.))),
)
(RUN/"candidate_3x_rate_parent/ik/ik_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
result={
 "spliced_prefix_rows":[0,prefix-1],
 "fields_exact_to_B_plan":checks,
 "all_prefix_fields_exact":all(checks.values()),
 "plan_package_sha256":str(final["package_sha256"]),
 "rows":len(final["source_frames"]),
 "metrics_after_splice":metrics
}
(RUN/"candidate_3x_rate_parent/ik/prefix_splice.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
