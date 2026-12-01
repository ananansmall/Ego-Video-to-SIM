from pathlib import Path
import heapq, json
import numpy as np
from scipy.spatial.transform import Rotation
from cb_large_range_sim import _build_scene
ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
PKG=ROOT/'examples/chairbottle/chair-full-luna-20261116-route-b/package'
ASSETS=PKG/'scene_assets'
scene,robot=_build_scene()
root_pose=robot.get_root_pose().to_transformation_matrix()
root_inv=np.linalg.inv(root_pose)
base_names=('base_link','wheel_motor_link1','wheel_motor_link2','wheel_motor_link3','wheel_motor_link4',
            'steer_motor_link1','steer_motor_link2','steer_motor_link3','steer_motor_link4')
robot_pts=[]
links={l.entity.get_name():l for l in robot.get_links()}
for name in base_names:
    if name not in links: continue
    link=links[name]
    L=root_inv@link.get_entity_pose().to_transformation_matrix()
    for shape in link.get_collision_shapes():
        S=shape.get_local_pose().to_transformation_matrix()
        v=np.asarray(shape.get_vertices(),dtype=float)
        if v.ndim==2 and v.shape[1]==3 and len(v):
            H=np.c_[v,np.ones(len(v))]
            robot_pts.append((L@S@H.T).T[:,:3])
robot_pts=np.concatenate(robot_pts)
radius=float(np.linalg.norm(robot_pts[:,:2],axis=1).max())
zmin,zmax=robot_pts[:,2].min(),robot_pts[:,2].max()

def obj_vertices(path):
    vals=[]
    for line in path.read_text(errors='ignore').splitlines():
        if line.startswith('v '): vals.append([float(x) for x in line.split()[1:4]])
    return np.asarray(vals)
obstacles=[]
for name in ('desk','table','chair'):
    v=obj_vertices(ASSETS/f'{name}.obj')
    lo=v.min(0); hi=v.max(0)
    # Vertices are already in the task world frame, as bound by geometry.json.
    obstacles.append(dict(name=name,lo=lo.tolist(),hi=hi.tolist()))
# Conservative collision-inflated AABB graph. A free path is sufficient for a
# route candidate; a blocked result is only a bound if known stands also clear.
step=.02
xmin,xmax=-.5,2.5
ymin,ymax=-1.5,1.8
nx=int(round((xmax-xmin)/step))+1; ny=int(round((ymax-ymin)/step))+1
blocked=np.zeros((nx,ny),dtype=bool)
for o in obstacles:
    lo=np.asarray(o['lo']); hi=np.asarray(o['hi'])
    # Only count a static collider if its vertical extent overlaps the measured base colliders.
    if hi[2] < zmin-.02 or lo[2] > zmax+.02: continue
    a=np.maximum(np.array([xmin,ymin]),lo[:2]-radius)
    b=np.minimum(np.array([xmax,ymax]),hi[:2]+radius)
    ix0=max(0,int(np.floor((a[0]-xmin)/step))); ix1=min(nx-1,int(np.ceil((b[0]-xmin)/step)))
    iy0=max(0,int(np.floor((a[1]-ymin)/step))); iy1=min(ny-1,int(np.ceil((b[1]-ymin)/step)))
    blocked[ix0:ix1+1,iy0:iy1+1]=True

def node(p): return (int(round((p[0]-xmin)/step)),int(round((p[1]-ymin)/step)))
def world(n): return np.array([xmin+n[0]*step,ymin+n[1]*step])
start=np.array([1.3,.97]); goal=np.array([.8465444450153005,.252193293382574])
sn,gn=node(start),node(goal)
# Check exact endpoint clearance via distances to uninflated rectangles.
def clear(p):
    ds=[]
    for o in obstacles:
        lo=np.asarray(o['lo'])[:2]; hi=np.asarray(o['hi'])[:2]
        d=np.maximum(np.maximum(lo-p,p-hi),0.)
        ds.append((o['name'],float(np.linalg.norm(d)-radius)))
    return ds

def astar():
    if blocked[sn] or blocked[gn]: return None
    q=[(np.linalg.norm(world(sn)-world(gn)),0.,sn)]
    prev={}; cost={sn:0.}
    while q:
        _,g,u=heapq.heappop(q)
        if u==gn:
            out=[u]
            while u in prev: u=prev[u]; out.append(u)
            out.reverse(); return [world(v).tolist() for v in out],g
        if g>cost.get(u,float('inf'))+1e-9: continue
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                if dx==0 and dy==0: continue
                v=(u[0]+dx,u[1]+dy)
                if not (0<=v[0]<nx and 0<=v[1]<ny) or blocked[v]: continue
                if dx and dy and (blocked[u[0]+dx,u[1]] or blocked[u[0],u[1]+dy]): continue
                ng=g+step*(2**.5 if dx and dy else 1)
                if ng+1e-9<cost.get(v,float('inf')):
                    cost[v]=ng;prev[v]=u
                    heapq.heappush(q,(ng+np.linalg.norm(world(v)-world(gn)),ng,v))
    return None
res=astar()
out={'robot_base_collider_links':[n for n in base_names if n in links],
     'robot_base_xy_radius_m':radius,'robot_base_local_z_extent_m':[float(zmin),float(zmax)],
     'robot_root_world_pose':root_pose.tolist(),'static_mesh_aabb_world_m':obstacles,
     'inflation_m':radius,'grid_step_m':step,
     'table_stand_xy_m':start.tolist(),'table_stand_clearance_by_static_aabb_m':clear(start),
     'wood_stand_xy_m':goal.tolist(),'wood_stand_clearance_by_static_aabb_m':clear(goal),
     'collision_free_path':None if res is None else res[0],
     'collision_free_path_length_m':None if res is None else res[1],
     'available_transfer_frames':114,'maximum_distance_at_25mm_per_frame_m':114*.025,
     'path_fits_per_frame_translation_budget':None if res is None else res[1] <= 114*.025}
( ROOT/'examples/chairbottle/chair-full-luna-20261116-route-b/corridor_preflight.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))