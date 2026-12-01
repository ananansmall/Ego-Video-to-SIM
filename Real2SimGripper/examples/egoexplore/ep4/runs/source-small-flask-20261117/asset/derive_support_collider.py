"""Derive a stable support foot from the lower portion of an upright reconstructed object."""
import json
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError

root=Path("examples/egoexplore/ep4/runs/source-small-flask-20261117/asset/registered")
m=trimesh.load(root/"small_flask_metric_collision.obj",force="mesh",process=False)
V=m.vertices.copy()
z0,z1=m.bounds[:,2]
height=z1-z0
center=m.center_mass[:2]
needed_margin=.08*float(min(m.extents[:2]))
choice=None
# Use the lowest cross-section that contains the center of mass projection.
for depth in np.arange(.0005,.12*height,.0005):
    lower=V[V[:,2]<=z0+depth,:2]
    if len(lower)<3:
        continue
    try:
        eq=ConvexHull(lower).equations
    except QhullError:
        continue
    margin=float(np.min(-(eq[:,:2]@center+eq[:,2])))
    if margin>=needed_margin:
        choice=(float(depth),margin,len(lower))
        break
assert choice is not None
cut,margin,n=choice
V[:,2]=np.maximum(0.,(V[:,2]-z0-cut)*height/(height-cut))
collision=trimesh.convex.convex_hull(V)
assert collision.is_watertight
collision.export(root/"small_flask_support_collider.obj")
report=dict(scope="estimated flat collision foot consistent with upright observed source and support plane; textured shape is unchanged",
            clipped_bottom_depth_mm=cut*1000,center_mass_support_margin_mm=margin*1000,
            footprint_min_margin_mm=needed_margin*1000,num_supplied_at_base=n,
            collider_extent_mm=(collision.extents*1000).tolist())
(root/"support_collider_geometry.json").write_text(json.dumps(report,indent=2)+"\n")
print(report)

