"""Measure exact bottle base/profile and run a flat-ground 10 mm drop control."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import sapien
import trimesh
from scipy.spatial import ConvexHull

ROOT = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
STAGE = ROOT / 'examples/chairbottle/stage5-contact-luna-high-20261112'
OLD = STAGE / 'chair-gravity-physics/run-v5-corrected'
OUT = STAGE / 'chair-gravity-placement'
BASELINE = OUT / 'baseline'
ASSETS = BASELINE / 'input-assets'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seat_measure(mesh, center, footprint, label):
    normals = mesh.face_normals
    upward = np.flatnonzero(normals[:, 2] > .75)
    tri = mesh.triangles[upward]
    # Sample 21 x 21 vertical rays through the bottle's horizontal footprint.
    xs = np.linspace(center[0]-footprint[0]/2, center[0]+footprint[0]/2, 21)
    ys = np.linspace(center[1]-footprint[1]/2, center[1]+footprint[1]/2, 21)
    points = np.array([(x,y) for x in xs for y in ys])
    heights = np.full(len(points), np.nan)
    for t in tri:
        a,b,c=t[:,:2]
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-12: continue
        lo=t[:,:2].min(0); hi=t[:,:2].max(0)
        mask=np.all((points>=lo-1e-9)&(points<=hi+1e-9),axis=1)
        ids=np.flatnonzero(mask)
        if not len(ids): continue
        p=points[ids]
        w0=((b[1]-c[1])*(p[:,0]-c[0])+(c[0]-b[0])*(p[:,1]-c[1]))/den
        w1=((c[1]-a[1])*(p[:,0]-c[0])+(a[0]-c[0])*(p[:,1]-c[1]))/den
        w2=1-w0-w1
        inside=(w0>=-1e-7)&(w1>=-1e-7)&(w2>=-1e-7)
        z=w0*t[0,2]+w1*t[1,2]+w2*t[2,2]
        heights[ids[inside]]=np.fmax(heights[ids[inside]],z[inside])
    valid=np.isfinite(heights)
    seat_center=np.nanmedian(heights) if valid.any() else float('nan')
    if valid.any():
        xy=points[valid]; zz=heights[valid]
        rng=np.random.default_rng(17); best=np.zeros(len(zz),dtype=bool)
        for _ in range(200):
            ids=rng.choice(len(zz),3,replace=False)
            A3=np.c_[xy[ids],np.ones(3)]
            if abs(np.linalg.det(A3))<1e-10: continue
            c3=np.linalg.solve(A3,zz[ids])
            inliers=np.abs(zz-(np.c_[xy,np.ones(len(xy))]@c3))<=.0015
            if inliers.sum()>best.sum(): best=inliers
        A=np.c_[xy[best],np.ones(best.sum())]
        coeff,*_=np.linalg.lstsq(A,zz[best],rcond=None)
        residual=zz[best]-A@coeff
        plane_fit=dict(z_x_slope=float(coeff[0]),z_y_slope=float(coeff[1]),
            slope_deg=float(np.degrees(np.arctan(np.linalg.norm(coeff[:2])))),
            inlier_ray_count=int(best.sum()),
            residual_p05_p50_p95_mm=(np.percentile(residual,[5,50,95])*1000).tolist())
    else:
        plane_fit=None
    # Convex support polygon of upward faces close to the local observed seat plane.
    plane_faces=tri[np.abs(tri[:,:,2].mean(1)-seat_center)<.005] if valid.any() else np.empty((0,3,3))
    xy=plane_faces[:,:,:2].reshape(-1,2) if len(plane_faces) else np.empty((0,2))
    hull_metrics=None
    if len(xy)>=3:
        hull=ConvexHull(xy)
        eq=hull.equations
        signed=-((eq[:,:2]@np.array(center[:2])+eq[:,2])/np.linalg.norm(eq[:,:2],axis=1))
        hull_metrics=dict(vertices=xy[hull.vertices].tolist(),com_min_inside_margin_m=float(signed.min()))
    return dict(name=label, bottle_footprint_m=footprint.tolist(), surface_ray_coverage=int(valid.sum()),
        surface_rays_total=len(points), center_support_z_m=float(seat_center),
        footprint_support_z_mm=(np.nanpercentile(heights,[5,50,95])*1000).tolist() if valid.any() else None,
        local_plane_fit=plane_fit, support_polygon=hull_metrics)


def section_profile(mesh):
    z0=float(mesh.bounds[0,2]); levels=(0.,.25,.5,1.,2.,3.,5.,10.,20.,50.)
    rows=[]
    for mm in levels:
        sec=mesh.section(plane_origin=[0,0,z0+mm/1000],plane_normal=[0,0,1])
        pts=np.empty((0,3)) if sec is None else sec.vertices
        rows.append(dict(height_above_bottom_mm=mm,n_vertices=len(pts),
            width_x_mm=float(np.ptp(pts[:,0])*1000) if len(pts) else None,
            width_y_mm=float(np.ptp(pts[:,1])*1000) if len(pts) else None))
    bottom_faces=mesh.vertices[mesh.faces]
    flat=np.all(bottom_faces[:,:,2] <= z0+1e-5,axis=1)
    area=0.
    if flat.any():
        t=bottom_faces[flat]
        area=float(.5*np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1).sum())
    return dict(zmin_m=z0,zmax_m=float(mesh.bounds[1,2]),height_m=float(mesh.extents[2]),
        bottom_face_area_mm2=area*1e6,sections=rows)


def flat_drop(mesh_path, frame):
    mesh=trimesh.load(mesh_path,force='mesh',process=False)
    center=mesh.bounds.mean(0)
    sim=sapien.Scene(); sim.set_timestep(1/250.)
    g=np.asarray(sim.physx_system.get_config().gravity)
    mat=sim.create_physical_material(1.,.9,0.)
    floor=sim.create_actor_builder()
    floor.add_box_collision(pose=sapien.Pose(p=[0.,0.,-.005]),half_size=[2.,2.,.005],material=mat)
    floor.build_static(name='ground')
    builder=sim.create_actor_builder(); builder.set_physx_body_type('dynamic')
    builder.add_convex_collision_from_file(str(mesh_path),material=mat)
    actor=builder.build(name='bottle')
    for comp in actor.get_components():
        if hasattr(comp,'mass'): comp.mass=.08
    half=float(mesh.extents[2]/2)
    actor.set_pose(sapien.Pose(p=[0.,0.,half+.010]))
    trace=[]
    for step in range(500):
        sim.step(); T=actor.get_pose().to_transformation_matrix()
        tilt=float(np.degrees(np.arccos(np.clip(T[2,2],-1,1))))
        ground_impulse=sum(float(np.linalg.norm(p.impulse)) for c in sim.get_contacts()
            for p in c.points if 'ground' in [b.get_entity().get_name() for b in c.bodies])
        trace.append((step,step/250,T[0,3],T[1,3],T[2,3],tilt,ground_impulse))
    trace=np.asarray(trace); tail=trace[-125:]
    drift=float(np.linalg.norm(tail[:,2:4]-trace[-1,2:4],axis=1).max()*1000)
    path=BASELINE/f'flat_F{frame}_trace.csv'
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(('step','time_s','x_m','y_m','z_m','tilt_deg','ground_impulse_Ns'));w.writerows(trace)
    return dict(frame=frame,variant='exact bottle convex hull on same-material flat box at z=0',gravity=g.tolist(),dt_s=.004,
        start_bottom_clearance_m=.010,steps=500,final_tilt_deg=float(trace[-1,5]),
        max_tilt_deg=float(trace[:,5].max()),tail_0p5s_xy_drift_max_mm=drift,
        bottom_height_m=float(mesh.extents[2]),pose_writes_after_spawn=0,trace=str(path))


def main():
    BASELINE.mkdir(parents=True,exist_ok=True)
    meshes={}
    for f in (198,588):
        p=ASSETS/f'bottle_F{f}.obj'; meshes[f]=trimesh.load(p,force='mesh',process=False)
    reports={}
    profile=section_profile(meshes[198])
    for f in (198,588):
        r=json.loads((OLD/f'F{f}_result.json').read_text())
        c=r['start_center_m']; m=meshes[f]
        support='wooden chair_0' if f==198 else 'white plastic chair_0'
        sm=trimesh.load(ASSETS/f'{support}.obj',force='mesh',process=False)
        place=seat_measure(sm,c,m.extents[:2],support)
        actual=json.loads((OLD/f'F{f}_result.json').read_text())
        reports[f]=dict(source_scene_sha256=sha(STAGE/f'shared-static-v5-gravity/final_scene_stage5_shared_F{f:03d}.glb'),
            dynamic_bottle_obj_sha256=sha(ASSETS/f'bottle_F{f}.obj'),exact_profile=profile,
            observed_seat=place,exact_convex_actual_seat_baseline={k:actual[k] for k in (
                'first_positive_support_impulse_time_s','cumulative_contact_impulse_Ns',
                'final_tilt_deg','maximum_tilt_deg','final_0p5s_xy_drift_max_mm')})
    flat=[flat_drop(ASSETS/f'bottle_F{f}.obj',f) for f in (198,588)]
    result=dict(input_stage5=str(STAGE/'shared-static-v5-gravity'),world_up='z',
        note='Before-fix diagnosis only: v5 meshes are immutable; object collision uses exact source-mesh convex hull; the flat control uses a static flat box with the same physical material (static 1.0, dynamic .9, restitution 0) as chair colliders; mass=.08kg, gravity default, dt=.004s.',
        bottle_cross_sections=profile,seats=reports,flat_controls=flat)
    (BASELINE/'before_fix_diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
