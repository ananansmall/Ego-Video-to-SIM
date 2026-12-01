"""Isolate the seat change after a verified 1/3-speed carry prefix."""
import json
import shutil
import sys
from pathlib import Path
import numpy as np

replay=Path("examples/456483158-mobile-grasp/scene_agile")
sys.path.insert(0,str(replay.resolve()))
from replay_paired_scene import package_sha256

run=Path("examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117")
regular=run/"candidate_3x_rate_parent"
late=run/"candidate_3x_geometry_v2_prefixsafe"
out=run/"candidate_3x_geometry_prefixexact_parent"
out.mkdir(exist_ok=True)
shutil.copytree(late/"package",out/"package",dirs_exist_ok=True)
path=out/"package"/"paired_targets.npz"
with np.load(path,allow_pickle=False) as a,np.load(regular/"package"/"paired_targets.npz",allow_pickle=False) as b:
    data={k:a[k].copy() for k in a.files}
    times=data["source_time_frames"]
    assert np.allclose(times,b["source_time_frames"],rtol=0,atol=1e-9)
    data["source_time_frames"]=times=b["source_time_frames"].copy()
    first=times<=180.
    assert "base_reference_se2" not in data
    replaced=[]
    for k,v in data.items():
        if v.ndim and len(v)==len(times) and k in b and v.shape==b[k].shape:
            if not np.array_equal(v[first],b[k][first]):
                v[first]=b[k][first]
                replaced.append(k)
assert np.allclose(data["T_world_pad"]@data["T_pad_object"],data["T_world_object"],atol=1e-9)
np.savez_compressed(path,**data)
with np.load(late/"ik"/"ik_plan.npz") as a,np.load(regular/"ik"/"ik_plan.npz") as b:
    plan={k:a[k].copy() for k in a.files}
    assert np.array_equal(a["arm_joint_indices"],b["arm_joint_indices"])
    assert np.array_equal(a["source_frames"],b["source_frames"])
    u=np.clip((times-180.)/22.,0.,1.)
    weight=u*u*(3-2*u)
    for k in ("base_se2","arm_joint_targets","position_error_mm","orientation_error_deg","joint_margin_deg"):
        original=plan[k]
        baseline=b[k].copy()
        if k=="base_se2":
            original[:,2]=np.unwrap(original[:,2])
            baseline[:,2]=np.unwrap(baseline[:,2])
            original[:,2]+=2*np.pi*round((baseline[first][-1,2]-original[first][-1,2])/(2*np.pi))
        w=weight.reshape((len(times),)+(1,)*(original.ndim-1))
        plan[k]=baseline*(1-w)+original*w
        plan[k][first]=b[k][first]
        assert np.array_equal(plan[k][first],b[k][first])
plan["package_sha256"]=np.array(package_sha256(out/"package"))
(out/"ik").mkdir()
np.savez_compressed(out/"ik"/"ik_plan.npz",**plan)
(out/"intervention.json").write_text(json.dumps({"fixed_control_source_frames":[0,180],
  "smoothstep_plan_blend_source_frames":[180,202],"changed_pair_prefix_fields":replaced,
  "scope":"one diagnostic with measured baseline carry preserved. IK error arrays over the blend are interpolated placeholders. All contact, error and release claims use the actual executed trace."},indent=2)+"\n")

