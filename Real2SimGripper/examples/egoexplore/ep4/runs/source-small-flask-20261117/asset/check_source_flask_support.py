"""Check the registered ep4 source flask and measured local bench as PhysX bodies."""
import argparse
import json
from pathlib import Path
import sapien.core as sapien
import numpy as np
from scipy.spatial.transform import Rotation

r=Path("examples/egoexplore/ep4/runs")
out=r/"source-small-flask-20261117"
pack=out/"asset/registered"
reg=json.loads((pack/"registered_asset.json").read_text())
source=json.loads((r/"ras-native-r1-20261117/scene_preflight/geometry_evidence.json").read_text())
bounds=np.asarray(source["tabletop_bounds_xy"])/reg["scale_ras_per_meter"]
T=np.load(pack/"placed_asset.npz",allow_pickle=False)["T_world_flask"]
z0=reg["source_plane_z_m"]
dt=.004
mass=.04
parser=argparse.ArgumentParser()
parser.add_argument("--collider",default="small_flask_metric_collision.obj")
parser.add_argument("--label",default="small_flask")
args=parser.parse_args()
def run(plane_offset):
    s=sapien.Scene();s.set_timestep(dt)
    mat=s.create_physical_material(.6,.5,0.)
    b=s.create_actor_builder();b.add_box_collision(half_size=[*np.diff(bounds,axis=1).ravel()/2,.02],material=mat)
    bench=b.build_static(name="source_black_bench")
    bench.set_pose(sapien.Pose([*bounds.mean(axis=1),z0-.02+plane_offset]))
    b=s.create_actor_builder()
    b.add_convex_collision_from_file(str(pack/args.collider),material=mat)
    body=b.build(name="source_small_flask")
    body.set_pose(sapien.Pose(T[:3,3]+[0,0,.015]))
    for c in body.get_components():
        if hasattr(c,"set_disable_gravity"): c.mass=mass
    rows=[]
    for i in range(500):
        s.step()
        impulse=0.
        for c in s.get_contacts():
            names={b.get_entity().get_name() for b in c.bodies}
            if names=={"source_black_bench","source_small_flask"}:
                impulse+=sum(abs(float(p.impulse[2])) for p in c.points if abs(float(p.normal[2]))>.8)
        pose=body.get_pose().to_transformation_matrix()
        pitch=float(np.degrees(Rotation.from_matrix(pose[:3,:3]).magnitude()))
        rows.append([i+1,(i+1)*dt,*pose[:3,3],pitch,impulse])
    return np.asarray(rows)
test=run(0.)
negative=run(-.08)
threshold=.5*mass*9.81*dt
n=125
drift=float(np.linalg.norm(test[-n:,2:4]-test[-1,2:4],axis=1).max()*1000)
numbers=dict(scope="isolated 250 Hz source object drop, calibrated support; object mass/material assumed for this simulation",
    source_frame=int(reg["source_frame"]),dt_s=dt,body_mass_kg=mass,support_height_m=z0,
    last_125_steps_over_half_weight=int((test[-n:,-1]>=threshold).sum()),
    final_xy_drift_mm=drift,final_tilt_deg=float(test[-1,5]),
    landing_height_difference_mm=float(1000*(test[-1,4]-z0)),
    displaced_support_final_height_difference_mm=float(1000*(negative[-1,4]-z0)),
    passed=bool((test[-n:,-1]>=threshold).all() and drift<3. and test[-1,5]<10.))
(pack/f"{args.label}_drop_audit.json").write_text(json.dumps(numbers,indent=2)+"\n")
np.savetxt(pack/f"{args.label}_drop_steps.csv",test,delimiter=",",comments="",
    header="step,sim_time_s,x_m,y_m,z_m,tilt_from_start_deg,support_vertical_impulse_ns")
print(json.dumps(numbers,indent=2))

