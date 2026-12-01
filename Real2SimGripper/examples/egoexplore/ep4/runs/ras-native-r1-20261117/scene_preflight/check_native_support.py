from pathlib import Path
import json, pickle, sys, subprocess
import numpy as np
import trimesh

repo=Path.cwd()
st=repo/'examples/egoexplore/ep4/runs'
native=st/'ep4-ras-05a6120-20261117-0954-stage3-recovery/ras'
meta=st/'ep4-vggt-confidence-20261117'
out=st/'ras-native-r1-20261117/scene_preflight'
out.mkdir(parents=True,exist_ok=True)
with (native/'_pre_dedup_masks.pkl').open('rb') as f:
 data=pickle.load(f)
with (meta/'wall_floor_masks.pkl').open('rb') as f:
 floor_masks=pickle.load(f)['floor_masks']
points=data['world_points']
conf=np.load(native/'recovery_cache/world_points_conf.npy',allow_pickle=False)
ras_to_native=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]])
align=json.loads((native/'coordinate_alignment.json').read_text())
rotation=np.asarray(align['R'])
normal=np.asarray(align['method_detail']['selected_floor_normal'])
assert np.allclose(rotation@normal,[0,0,1],atol=1e-5)
scene=trimesh.load(str(native/'final_scene.glb'),force='scene',process=False)
grid_mat,grid_key=scene.graph['grid_z0']
grid=scene.geometry[grid_key]
assert isinstance(grid,trimesh.path.Path3D)
grid_points=trimesh.transform_points(grid.vertices,np.linalg.inv(ras_to_native)@grid_mat)
assert np.max(np.abs(grid_points[:,2]))<1e-8
floor=[]
for mask in floor_masks:
 j=int(mask['frame_id']); mask=np.asarray(mask['mask'],bool)
 z=points[j][mask,2]
 floor.extend(z[::16].tolist())
z=np.asarray(floor)
floor_inlier=z[np.isfinite(z)&(np.abs(z)<=.05)]
assert len(floor_inlier)>1000

# This bounded tabletop patch is sampled in four views of the black bench.
# It identifies a candidate physical support in the reconstruction frame, not a source release.
xb=(-.78,-.52)
yb=(-1.44,-1.15)
views=[]
for j in (7,8,9,10):
 v=points[j]
 rgb=data['images_dict'][j]
 inside=(v[...,0]>=xb[0])&(v[...,0]<=xb[1])&(v[...,1]>=yb[0])&(v[...,1]<=yb[1])
 dark=np.mean(rgb,axis=2)<110
 near=(v[...,2]>=.409)&(v[...,2]<=.466)
 selected=v[inside&dark&near&(conf[j]>=3)]
 assert len(selected)>1000
 h, _, _=np.histogram2d(selected[:,0],selected[:,1],bins=(4,4),range=(xb,yb))
 q=np.quantile(selected[:,2],[.05,.5,.95])
 views.append(dict(ras_frame=j,source_frame=int(np.linspace(0,3108,41).astype(int)[j]),
                   points=len(selected),z_quantiles=q.tolist(),nonempty_xy_bins=int((h>=10).sum())))
height=float(np.median([v['z_quantiles'][1] for v in views]))
# Tests use the same surveyed frame. The coarse full z0 rectangle is an isolated fixture.
def plane(path, x,y,z):
    trimesh.Trimesh(vertices=[[x[0],y[0],z],[x[1],y[0],z],[x[1],y[1],z],[x[0],y[1],z]],
                    faces=[[0,1,2],[0,2,3]],process=False).export(path)
plane(out/'floor_z0_collision.obj',(-.5,.5),(-.5,.5),0.)
plane(out/'bench_local_collision.obj',xb,yb,height)
summary=dict(scene=str(native/'final_scene.glb'),scene_to_ras=np.linalg.inv(ras_to_native).tolist(),
             scene_grid='visual only (Path3D, all vertices on z=0 after inverse export rotation)',
             floor_alignment_stage=align['alignment_stage'],floor_selected_plane_mean_distance=align['method_detail']['floor_mean_distance'],
             floor_near_z0_samples=len(floor_inlier),floor_near_z0_fraction=float(len(floor_inlier)/len(z)),
             floor_near_z0_quantiles=np.quantile(floor_inlier,[.05,.5,.95]).tolist(),
             tabletop_bounds_xy=[list(xb),list(yb)],candidate_tabletop_height=height,tabletop_views=views,
             scope='isolated sphere probes in RAS units; does not certify physical scene metric scale, bottle release, or full robot collision')
(out/'geometry_evidence.json').write_text(json.dumps(summary,indent=2)+'\n')
for name,top in [('floor_z0',0.),('bench_local',height)]:
 cmd=[sys.executable,'scripts/analysis/probe_scene_floor.py',str(out/(name+'_collision.obj')),
      str(out/(name+'_probe.json')),'--height',str(top)]
 subprocess.run(cmd,check=True)
print(json.dumps(summary,indent=2))
