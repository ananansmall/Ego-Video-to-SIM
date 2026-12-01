from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
import sapien.core as sapien
import trimesh

d=Path('examples/egoexplore/ep4/runs/ras-native-r1-20261117/scene_preflight')
info=json.loads((d/'geometry_evidence.json').read_text())
s=trimesh.load(info['scene'],force='scene',process=False)
m,key=s.graph['bottle_0']
v=trimesh.transform_points(s.geometry[key].vertices,np.asarray(info['scene_to_ras'])@m)
origin=(v.min(0)+v.max(0))*.5
asset=trimesh.Trimesh(vertices=v-origin,faces=s.geometry[key].faces,process=False)
hull=asset.convex_hull
hull.export(d/'native_bottle0_collision.obj')
scene=sapien.Scene()
scene.set_timestep(.004)
material=scene.create_physical_material(.6,.5,0)
b=scene.create_actor_builder()
b.add_nonconvex_collision_from_file(str(d/'bench_local_collision.obj'),material=material)
b.build_static(name='bench')
b=scene.create_actor_builder()
b.add_convex_collision_from_file(str(d/'native_bottle0_collision.obj'),material=material)
body=b.build(name='bottle_0')
body.set_pose(sapien.Pose(p=origin))
steps=[]
for i in range(500):
 scene.step()
 pose=body.get_pose().to_transformation_matrix()
 support=0.
 for contact in scene.get_contacts():
  names = tuple(one.get_entity().get_name() for one in contact.bodies)
  if set(names)=={'bottle_0','bench'}:
   support+=sum(float(abs(one.impulse[2])) for one in contact.points)
 steps.append([i+1,(i+1)*.004,*pose[:3,3],support,
              np.rad2deg(Rotation.from_matrix(pose[:3,:3]).magnitude())])
v=np.asarray(steps)
np.savetxt(d/'native_bottle0_bench_physics.csv',v,delimiter=',',
           header='step,time_s,x_ras,y_ras,z_ras,vertical_support_impulse_ns,rotation_from_start_deg',comments='')
drop=dict(scope='free native convex bottle in the isolated bench fixture; model scale and mass not a source measurement',
          initial_bottom_ras=float(asset.bounds[0,2]+origin[2]),bench_height_ras=info['candidate_tabletop_height'],
          last_125_steps_with_support=int(np.count_nonzero(v[-125:,5]>1e-7)),
          last_125_peak_xy_drift=float(np.linalg.norm(v[-125:,2:4]-v[-1,2:4],axis=1).max()),
          net_xy_change=float(np.linalg.norm(v[-1,2:4]-origin[:2])),
          final_rotation_from_start_deg=float(v[-1,6]),
          finished_settled_on_bench=bool(np.all(v[-125:,5]>1e-7)
                                         and np.linalg.norm(v[-125:,2:4]-v[-1,2:4],axis=1).max()<.003))
(d/'native_bottle0_bench_probe.json').write_text(json.dumps(drop,indent=2)+'\n')
print(json.dumps(drop,indent=2))
