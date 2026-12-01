from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation
import trimesh

parser=argparse.ArgumentParser()
parser.add_argument("--scale",type=float,required=True)
parser.add_argument("--rim-section-m",type=float)
args=parser.parse_args()
name=f"free-body-scale-{args.scale:.3f}"
if args.rim_section_m is not None:
    name+=f"-rim-{args.rim_section_m*1000:.1f}mm"
out=Path.cwd()/name
out.mkdir(exist_ok=True)
source=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/actual-flask-sam3d-20261112/flask_F509_sam3d_local.glb')
mesh=next(iter(trimesh.load(source,force='scene').geometry.values()))
vertices=np.asarray(mesh.vertices)
# Same-sample footprint midpoint, with local +Y rotated to simulation +Z.
meters=args.scale
metric=meters*vertices[:,[0,2,1]]*np.array([1,-1,1])
hull=trimesh.Trimesh(vertices=metric,faces=mesh.faces,process=False).convex_hull
rim_diameter=None
if args.rim_section_m is not None:
    zmin=hull.vertices[:,2].min()
    zrim=zmin+args.rim_section_m
    a,b=hull.vertices[hull.edges_unique].transpose(1,0,2)
    crosses=(a[:,2]<zrim)!=(b[:,2]<zrim)
    a,b=a[crosses],b[crosses]
    factor=(zrim-a[:,2])/(b[:,2]-a[:,2])
    rim=a+(b-a)*factor[:,None]
    if len(rim)<3:
        raise ValueError("No valid base section in source collision hull")
    rim[:,2]=zmin
    rim_diameter=np.ptp(rim[:,:2],axis=0)*1000
    points=np.r_[hull.vertices[hull.vertices[:,2]>=zrim],rim]
    hull=trimesh.convex.convex_hull(points)
mesh_path=out/'flask_metric_drop_probe_collision.obj'
hull.export(mesh_path)
z_table=.754
dt=.004
results=[]
for tilt in (0.,3.,5.):
    scene=sapien.Scene()
    scene.set_timestep(dt)
    mat=scene.create_physical_material(.5,.5,0.)
    surface=scene.create_actor_builder()
    surface.add_box_collision(pose=sapien.Pose(p=[0,0,z_table-.02]),half_size=[.30,.24,.02],material=mat)
    table=surface.build_static(name='counter')
    builder=scene.create_actor_builder()
    builder.add_convex_collision_from_file(str(mesh_path),material=mat)
    bottle=builder.build(name='flask')
    rigid=next(c for c in bottle.get_components() if hasattr(c,'set_mass'))
    rigid.mass=.08
    initial_R=Rotation.from_euler('x',tilt,degrees=True)
    q=initial_R.as_quat()[[3,0,1,2]]
    lowest=np.min(initial_R.apply(hull.vertices)[:,2])
    bottle.set_pose(sapien.Pose(p=[0,0,z_table-lowest+.005],q=q))
    poses=[]
    first_contact=None
    loaded_steps=[]
    for i in range(500):
        scene.step()
        pose=bottle.get_pose()
        poses.append(pose.to_transformation_matrix())
        loaded=any(np.linalg.norm(p.impulse)>1e-7 for c in scene.get_contacts() for p in c.points)
        loaded_steps.append(loaded)
        if first_contact is None and loaded:
            first_contact=i+1
    poses=np.asarray(poses)
    endpoint=poses[-1]
    bottom=np.min((hull.vertices@endpoint[:3,:3].T+endpoint[:3,3])[:,2])
    pitch=float(np.degrees(np.arccos(np.clip(endpoint[2,2],-1.,1.))))
    record=dict(tilt_initial_deg=tilt,final_tilt_deg=pitch,
                elapsed_s=dt*len(poses),last_half_second_supported_steps=sum(loaded_steps[-125:]),first_contact_s=None if first_contact is None else first_contact*dt,
                final_bottom_above_counter_mm=float((bottom-z_table)*1000),
                lateral_displacement_mm=float(np.linalg.norm(endpoint[:2,3])*1000),
                final_half_second_drift_mm=float(np.linalg.norm(poses[-125:,:3,3]-endpoint[:3,3],axis=1).max()*1000))
    results.append(record)
    print(record)
report=dict(status='free-body collision probe, no robot or AGILE',mesh=source.as_posix(),
            mesh_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),collider=mesh_path.name,
            scale_m_per_local_unit=meters,counter_z_m=z_table,drop_height_mm=5.,timestep_s=dt,
            rim_section_m=args.rim_section_m,
            rim_dimensions_mm=None if rim_diameter is None else rim_diameter.tolist(),
            friction=.5,mass_kg=.08,results=results)
(out/'flask_free_body_probe.json').write_text(json.dumps(report,indent=2)+'\n')
