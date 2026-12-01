from pathlib import Path
import heapq,json
import numpy as np
import trimesh
from shapely.geometry import Polygon, LineString, Point, MultiPoint
from shapely.ops import unary_union
from shapely.affinity import rotate, translate
from shapely.prepared import prep
from cb_large_range_sim import _build_scene
ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
ATT=ROOT/'examples/chairbottle/chair-full-luna-20261116-route-b'
ASSETS=ATT/'package'/'scene_assets'
_,robot=_build_scene()
rootM=robot.get_root_pose().to_transformation_matrix(); rootI=np.linalg.inv(rootM)
base_names=('base_link','wheel_motor_link1','wheel_motor_link2','wheel_motor_link3','wheel_motor_link4',
            'steer_motor_link1','steer_motor_link2','steer_motor_link3','steer_motor_link4')
links={l.entity.get_name():l for l in robot.get_links()}; pts=[]
for name in base_names:
    if name not in links: continue
    l=links[name]; L=rootI@l.get_entity_pose().to_transformation_matrix()
    for sh in l.get_collision_shapes():
        v=np.asarray(sh.get_vertices(),dtype=float)
        if v.ndim!=2 or v.shape[1]!=3 or len(v)==0: continue
        H=np.c_[v,np.ones(len(v))]
        pts.append((L@sh.get_local_pose().to_transformation_matrix()@H.T).T[:,:3])
pts=np.concatenate(pts)
foot=MultiPoint(pts[:,:2]).convex_hull
zmin,zmax=float(pts[:,2].min()),float(pts[:,2].max())
obstacles={}
for name in ('desk','table','chair'):
    mesh=trimesh.load(ASSETS/f'{name}.obj',force='mesh',process=False)
    tris=np.asarray(mesh.triangles)
    polys=[]
    for tri in tris:
        if tri[:,2].max()<zmin-.01 or tri[:,2].min()>zmax+.01: continue
        xy=tri[:,:2]
        poly=Polygon(xy)
        if poly.area>1e-8: polys.append(poly)
        else:
            line=LineString(xy)
            if line.length>1e-5: polys.append(line.buffer(.006))
    obstacles[name]=unary_union(polys).buffer(.005) if polys else Polygon()
starts={'table_start_yaw270':[1.3,.97,4.71238898038469],
        'table_start_yaw180':[1.3,.97,3.141592653589793],
        'wood_yaw180':[.8465444450153005,.252193293382574,3.141592653589793],
        'wood_yaw270':[.8465444450153005,.252193293382574,4.71238898038469]}
def pose_poly(x,y,yaw):
    return translate(rotate(foot,np.degrees(yaw),origin=(0,0)),xoff=x,yoff=y)
def collides(poly): return [n for n,o in obstacles.items() if not o.is_empty and poly.intersects(o)]
checks={name:collides(pose_poly(*pose)) for name,pose in starts.items()}
# 2 cm center grid at fixed known table heading; check actual rotated convex collision hull
step=.02; xmin,xmax=-.4,2.3; ymin,ymax=-1.2,1.7
nx=int(round((xmax-xmin)/step))+1; ny=int(round((ymax-ymin)/step))+1
rot=rotate(foot,270,origin=(0,0)); blocked=np.zeros((nx,ny),bool)
obs=prep(unary_union(list(obstacles.values())))
for ix in range(nx):
    x=xmin+ix*step
    for iy in range(ny):
        y=ymin+iy*step
        blocked[ix,iy]=obs.intersects(translate(rot,xoff=x,yoff=y))
def node(x,y):return (round((x-xmin)/step),round((y-ymin)/step))
def world(n):return [xmin+n[0]*step,ymin+n[1]*step]
sn=node(1.3,.97);gn=node(.8465444450153005,.252193293382574)
res=None
if not blocked[sn] and not blocked[gn]:
 q=[(np.hypot(sn[0]-gn[0],sn[1]-gn[1]),0,sn)];cost={sn:0};prev={}
 while q:
  _,g,u=heapq.heappop(q)
  if u==gn:
   path=[u]
   while u in prev:u=prev[u];path.append(u)
   path.reverse();res=([world(v) for v in path],g*step);break
  if g>cost.get(u,1e99):continue
  for dx in (-1,0,1):
   for dy in (-1,0,1):
    if not (dx or dy):continue
    v=(u[0]+dx,u[1]+dy)
    if not (0<=v[0]<nx and 0<=v[1]<ny) or blocked[v]:continue
    if dx and dy and (blocked[u[0]+dx,u[1]] or blocked[u[0],u[1]+dy]):continue
    ng=g+(2**.5 if dx and dy else 1)
    if ng<cost.get(v,1e99):
     cost[v]=ng;prev[v]=u
     heapq.heappush(q,(ng+np.hypot(v[0]-gn[0],v[1]-gn[1]),ng,v))
out={'robot_base_links':list(links),'measured_base_footprint_local_xy':foot.exterior.coords[:],
     'base_vertical_extent_m':[zmin,zmax],
     'static_projected_collision_area_m2':{n:float(o.area) for n,o in obstacles.items()},
     'known_stand_collision_checks_by_actual_mesh_projection':checks,
     'path_fixed_yaw_270_collision_free':res is not None,
     'path_fixed_yaw_270_length_m':None if res is None else res[1],
     'path_fixed_yaw_270_points_m':None if res is None else res[0],
     'available_frames':114,'max_translation_length_m':114*.025,
     'fits_source_transfer_budget':None if res is None else res[1]<=114*.025}
(ATT/'corridor_preflight_polygon.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))