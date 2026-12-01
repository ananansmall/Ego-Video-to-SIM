"""Verify the measured 5 mm base ring at v5 chair poses and local wood offsets."""
import csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
import sapien,trimesh

ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
STAGE=ROOT/'examples/chairbottle/stage5-contact-luna-high-20261112'
OUT=STAGE/'chair-gravity-placement'
BASE=OUT/'baseline/input-assets';V5=STAGE/'shared-static-v5-gravity'
OLD=STAGE/'chair-gravity-physics/run-v5-corrected'
RING5=OUT/'collision/bottle_collision_5mm.obj'
RUN=OUT/'ring5-tests'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def center(frame):return np.array(json.loads((OLD/f'F{frame}_result.json').read_text())['start_center_m'])

def run_case(tag,frame,variant,support,delta=(0.,0.),z_center=None):
    src=center(frame)
    obj=trimesh.load(BASE/f'bottle_F{frame}.obj',force='mesh',process=False)
    if support=='flat':
        p=np.array([0.,0.,obj.extents[2]/2])
    else:
        p=src.copy()
    if z_center is not None:p[2]=z_center
    p[:2]+=delta
    sim=sapien.Scene();sim.set_timestep(1/250.)
    gravity=np.asarray(sim.physx_system.get_config().gravity,dtype=float)
    mat=sim.create_physical_material(1.,.9,0.)
    if support=='flat':
        floor=sim.create_actor_builder();floor.add_box_collision(pose=sapien.Pose(p=[0,0,-.005]),half_size=[2,2,.005],material=mat);floor.build_static(name='ground')
        expected='ground'
    else:
        for node in ('wooden chair_0','white plastic chair_0','table_0'):
            b=sim.create_actor_builder();b.add_nonconvex_collision_from_file(str(BASE/f'{node}.obj'),material=mat);b.build_static(name=node)
        sim.add_ground(0.)
        expected='wooden chair_0' if frame==198 else 'white plastic chair_0'
    body=sim.create_actor_builder();body.set_physx_body_type('dynamic');body.add_convex_collision_from_file(str(RING5 if variant=='ring5' else BASE/f'bottle_F{frame}.obj'),material=mat)
    actor=body.build(name='bottle')
    for c in actor.get_components():
        if hasattr(c,'mass'):c.mass=.08
    actor.set_pose(sapien.Pose(p=[p[0],p[1],p[2]+.010]))
    trace=[];total={};first=None
    for step in range(500):
        sim.step();T=actor.get_pose().to_transformation_matrix();tilt=float(np.degrees(np.arccos(np.clip(T[2,2],-1,1))))
        imp={}
        for c in sim.get_contacts():
            a,b=(x.get_entity().get_name() for x in c.bodies)
            if 'bottle' not in (a,b):continue
            other=b if a=='bottle' else a
            v=sum(float(np.linalg.norm(x.impulse)) for x in c.points);imp[other]=imp.get(other,0.)+v
        for n,v in imp.items():
            total[n]=total.get(n,0.)+v
            if v>1e-6 and n==expected and first is None:first=step
        trace.append((step,step/250,T[0,3],T[1,3],T[2,3],tilt,imp.get(expected,0.),
                      imp.get('ground',0.),imp.get('table_0',0.),imp.get('wooden chair_0',0.),imp.get('white plastic chair_0',0.)))
    a=np.asarray(trace);tail=a[-125:];final=a[-1,2:5]
    drift=float(np.linalg.norm(tail[:,2:4]-final[:2],axis=1).max()*1000)
    out=RUN/f'{tag}.csv'
    with out.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(('step','time_s','x_m','y_m','z_m','tilt_deg','expected_support_impulse_Ns','ground_impulse_Ns','table_impulse_Ns','wood_impulse_Ns','white_impulse_Ns'));w.writerows(a)
    names=['table_0','wooden chair_0','white plastic chair_0']
    if support=='flat':
        expected_idx=7; unexpected=np.zeros(len(a),bool)
    else:
        expected_idx=8+names.index(expected)
        other_cols=[8+i for i,n in enumerate(names) if n!=expected]
        unexpected=(a[:,7]>1e-6)|(a[:,other_cols]>1e-6).any(axis=1)
    expected_load=a[:,expected_idx]>1e-6
    tail_only=int(np.sum(expected_load[-125:]&~unexpected[-125:]))
    return dict(case=tag,frame=frame,variant=variant,support=support,expected_support=expected,
      xy_delta_m=list(delta),support_center_z_before_drop_m=float(p[2]),drop_m=.010,
      gravity_m_s2=gravity.tolist(),dt_s=.004,mass_kg=.08,physical_material=[1.,.9,0.],steps=500,
      first_support_impulse_step=first,first_support_impulse_time_s=None if first is None else first/250,
      cumulative_impulse_Ns=total,final_tilt_deg=float(a[-1,5]),max_tilt_deg=float(a[:,5].max()),
      final_0p5s_xy_drift_mm=drift,final_0p5s_xyz_range_mm=float(np.linalg.norm(np.ptp(tail[:,2:5],axis=0))*1000),
      unexpected_or_ground_contact_steps=int(unexpected.sum()),tail_expected_support_only_steps=tail_only,
      pose_writes_after_spawn=0,trace_csv=str(out))

def main():
    RUN.mkdir(parents=True,exist_ok=True)
    shutil.copy2('/tmp/chairbottle-v5-ring5-ab/case_collision.obj',RING5)
    centers={};poses={}
    G=np.eye(4);G[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]]
    for f in (0,198,588):
        s=trimesh.load(V5/f'final_scene_stage5_shared_F{f:03d}.glb',force='scene',process=False)
        n=next(n for n in s.graph.nodes_geometry if 'plastic bottle' in n.lower());T,g=s.graph[n]
        m=s.geometry[g].copy();m.apply_transform(T);m.apply_transform(G);c=m.bounds.mean(0);centers[str(f)]=c.tolist();P=np.eye(4);P[:3,3]=c;poses[str(f)]=P.tolist()
    manifest=dict(source_v5_sha256={str(f):sha(V5/f'final_scene_stage5_shared_F{f:03d}.glb') for f in (0,198,588)},
      exact_obj_sha256={str(f):sha(BASE/f'bottle_F{f}.obj') for f in (198,588)},ring5_collision_sha256=sha(RING5),
      bottle_local_pivot='bounds center; z-up; shared with visual mesh; visual GLBs untouched',
      T_world_object_room_zup=poses,bottle_centers_world_m=centers,
      grasp_strip_center_offset_m=[-.00666,-.00596,.055],grasp_strip_width_m=.02765,
      ring_profile='v5 source-mesh section at +5mm above bottom, 51.16 x 48.21mm; source mesh retained above the cut')
    (OUT/'collision_manifest_5mm.json').write_text(json.dumps(manifest,indent=2)+'\n')
    placements=[
      ('wood_seed',198,'seat',(0.,0.),None),
      ('wood_plus15_plus25',198,'seat',(.015,.025),.3016048646216952),
      ('wood_plus20_plus30',198,'seat',(.020,.030),.301264513760545),
      ('wood_plus10_plus20',198,'seat',(.010,.020),.3019175490284314),
      ('white_seed',588,'seat',(0.,0.),None),
      ('white_plus3x',588,'seat',(.003,0.),float(center(588)[2]+.006266594159011506*.003)),
      ('flat5_F198',198,'flat',(0.,0.),None),
    ]
    result=[run_case(tag,f,'ring5' if tag!='flat5_F198' else 'ring5',support,d,z)
            for tag,f,support,d,z in placements]
    (RUN/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
