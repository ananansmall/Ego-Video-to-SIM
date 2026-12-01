"""A/B exact vs evidence-based flat-foot collision for chair support."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import sapien
import trimesh

ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
STAGE=ROOT/'examples/chairbottle/stage5-contact-luna-high-20261112'
OUT=STAGE/'chair-gravity-placement'
BASE=OUT/'baseline/input-assets'
V5=STAGE/'shared-static-v5-gravity'
OLD=STAGE/'chair-gravity-physics/run-v5-corrected'
RUN=OUT/'ab-tests'
G4=np.array([[1.,0.,0.,0.],[0.,0.,-1.,0.],[0.,1.,0.,0.],[0.,0.,0.,1.]])


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def bottle_world_center(frame):
    scene=trimesh.load(V5/f'final_scene_stage5_shared_F{frame:03d}.glb',force='scene',process=False)
    node=next(n for n in scene.graph.nodes_geometry if 'plastic bottle' in n.lower())
    T,name=scene.graph[node]
    mesh=scene.geometry[name].copy();mesh.apply_transform(T);mesh.apply_transform(G4)
    center=mesh.bounds.mean(0)
    T_world=np.eye(4);T_world[:3,3]=center
    local=mesh.copy().apply_translation(-center)
    return center,T_world,local


def export_flat_ring(src, out, ring_z_mm=3.):
    mesh=trimesh.load(src,force='mesh',process=False)
    zmin=float(mesh.bounds[0,2]); sec=mesh.section(plane_origin=[0,0,zmin+ring_z_mm/1000],plane_normal=[0,0,1])
    if sec is None or len(sec.vertices)<8: raise ValueError('No measured lower cross-section for support ring')
    ring=sec.vertices.copy(); ring[:,2]=zmin
    points=np.concatenate([mesh.vertices,ring],axis=0)
    hull=trimesh.points.PointCloud(points).convex_hull
    hull.export(out)
    return dict(ring_height_above_bottom_mm=ring_z_mm,ring_sample_count=int(len(ring)),
        ring_cross_section_x_y_mm=(np.ptp(sec.vertices[:,:2],axis=0)*1000).tolist(),
        original_bottom_face_area_mm2=float(sum(.5*np.linalg.norm(np.cross(t[1]-t[0],t[2]-t[0]))
            for t in mesh.triangles[np.all(mesh.triangles[:,:,2]<=zmin+1e-5,axis=1)])*1e6),
        corrected_hull_bounds_mm=(hull.bounds*1000).tolist())


def run_trial(frame, variant, placement, bottle_path, support_kind, xy_delta=(0.,0.)):
    assets=BASE
    mesh=trimesh.load(assets/f'bottle_F{frame}.obj',force='mesh',process=False)
    center=np.array(json.loads((OLD/f'F{frame}_result.json').read_text())['start_center_m'])
    if support_kind=='flat':
        center=np.array([0.,0.,mesh.extents[2]/2])
    center[:2]+=xy_delta
    sim=sapien.Scene(); sim.set_timestep(1/250.)
    gravity=np.asarray(sim.physx_system.get_config().gravity,dtype=float)
    mat=sim.create_physical_material(1.,.9,0.)
    if support_kind=='flat':
        floor=sim.create_actor_builder(); floor.add_box_collision(
            pose=sapien.Pose(p=[0,0,-.005]),half_size=[2.,2.,.005],material=mat)
        floor.build_static(name='ground')
    else:
        for node in ('wooden chair_0','white plastic chair_0','table_0'):
            b=sim.create_actor_builder(); b.add_nonconvex_collision_from_file(str(assets/f'{node}.obj'),material=mat)
            b.build_static(name=node)
        sim.add_ground(0.)
    body=sim.create_actor_builder(); body.set_physx_body_type('dynamic')
    body.add_convex_collision_from_file(str(bottle_path),material=mat)
    actor=body.build(name='bottle')
    for comp in actor.get_components():
        if hasattr(comp,'mass'): comp.mass=.08
    actor.set_pose(sapien.Pose(p=[center[0],center[1],center[2]+.010]))
    expected='ground' if support_kind=='flat' else ('wooden chair_0' if frame==198 else 'white plastic chair_0')
    trace=[]; first=None; total={}
    for step in range(500):
        sim.step(); T=actor.get_pose().to_transformation_matrix()
        tilt=float(np.degrees(np.arccos(np.clip(T[2,2],-1,1))))
        imp={}
        for c in sim.get_contacts():
            a,b=(o.get_entity().get_name() for o in c.bodies)
            if 'bottle' not in (a,b): continue
            other=b if a=='bottle' else a
            value=sum(float(np.linalg.norm(p.impulse)) for p in c.points)
            imp[other]=imp.get(other,0.)+value
        for name,value in imp.items():
            total[name]=total.get(name,0.)+value
            if value>1e-6 and first is None and name==expected: first=step
        trace.append((step,step/250,T[0,3],T[1,3],T[2,3],tilt,
                      imp.get(expected,0.),imp.get('ground',0.),imp.get('table_0',0.),
                      imp.get('wooden chair_0',0.),imp.get('white plastic chair_0',0.)))
    trace=np.asarray(trace); tail=trace[-125:]
    final=trace[-1,2:5]
    drift=float(np.linalg.norm(tail[:,2:4]-final[:2],axis=1).max()*1000)
    tail_xyz=float(np.linalg.norm(np.ptp(tail[:,2:5],axis=0))*1000)
    p=RUN/f'{support_kind}_F{frame}_{variant}_{xy_delta[0]:+.3f}_{xy_delta[1]:+.3f}.csv'
    with p.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(('step','time_s','x_m','y_m','z_m','tilt_deg','expected_support_impulse_Ns','ground_impulse_Ns','table_impulse_Ns','wood_impulse_Ns','white_impulse_Ns'));w.writerows(trace)
    return dict(frame=frame,variant=variant,support_kind=support_kind,expected_support=expected,
        placement_xy_delta_m=list(xy_delta),start_center_plus_drop_m=[center[0],center[1],center[2]+.010],
        gravity=gravity.tolist(),dt_s=.004,steps=500,mass_kg=.08,material_static_dynamic_restitution=[1.,.9,0.],
        first_expected_support_impulse_step=first,first_expected_support_impulse_time_s=None if first is None else first/250,
        cumulative_impulse_Ns=total,final_tilt_deg=float(trace[-1,5]),maximum_tilt_deg=float(trace[:,5].max()),
        final_0p5s_xy_drift_max_mm=drift,final_0p5s_xyz_range_mm=tail_xyz,
        no_ground_contact=bool(total.get('ground',0.)==0),pose_writes_after_spawn=0,trace_csv=str(p))


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    exact=BASE/'bottle_F198.obj'; corrected=OUT/'collision/flat_ring_3mm.obj'
    corrected.parent.mkdir(parents=True,exist_ok=True)
    ring=export_flat_ring(exact,corrected,3.)
    exact_profile=trimesh.load(exact,force='mesh',process=False)
    centers={};poses={}
    for f in (0,198,588):
        centers[str(f)],pose,_=bottle_world_center(f); poses[str(f)]=pose.tolist()
    coll_exact=trimesh.load(exact,force='mesh',process=False);coll_fixed=trimesh.load(corrected,force='mesh',process=False)
    def strip_width(mesh):
        z=float(mesh.bounds[0,2]+.055); sec=mesh.section(plane_origin=[0,0,z],plane_normal=[0,0,1])
        return None if sec is None else (np.ptp(sec.vertices[:,:2],axis=0)*1000).tolist()
    manifest=dict(source_glb_sha256={str(f):sha(V5/f'final_scene_stage5_shared_F{f:03d}.glb') for f in (0,198,588)},
        source_bottle_obj_sha256={str(f):sha(BASE/f'bottle_F{f}.obj') for f in (198,588)},
        original_collision_sha256=sha(exact),corrected_collision_sha256=sha(corrected),
        shared_collision_frame='bottle-local z-up, pivot at original visual mesh bounds center; only local collision asset changes',
        bottle_object_centers_world_m={f:v.tolist() for f,v in centers.items()},T_world_object_room_zup=poses,
        collision_ring=ring,grasp_strip_center_offset_m=[-.00666,-.00596,.055],grasp_strip_width_x_m=.02765,
        exact_vs_corrected_grasp_strip_xy_width_mm=dict(exact=strip_width(coll_exact),corrected=strip_width(coll_fixed)))
    (OUT/'collision_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    results=[]
    for frame in (198,588):
        for support in ('flat','seat'):
            for variant,path in (('exact',BASE/f'bottle_F{frame}.obj'),('flat_ring_3mm',corrected)):
                # On flat the pivot is local; on the seat preserve exact v5 seed position.
                results.append(run_trial(frame,variant,'seed',path,support))
    (RUN/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'ring':ring,'results':results},indent=2))

if __name__=='__main__':main()
