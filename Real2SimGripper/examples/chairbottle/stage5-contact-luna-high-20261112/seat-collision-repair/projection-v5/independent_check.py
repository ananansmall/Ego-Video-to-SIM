"""Independent perturbation, white negative control, and unsupported-area check."""
import json, shutil, sys
from pathlib import Path
import numpy as np
import trimesh

repo=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
stage=repo/'examples/chairbottle/stage5-contact-luna-high-20261112'
out=stage/'seat-collision-repair/projection-v5'
sys.path.insert(0,str(stage/'chair-gravity-placement/scripts/compat'))
import test_ring5_placements as phys
import diagnose_chair_placement as diag

assets=stage/'chair-gravity-physics/run-v5-corrected/assets'
repair=out/'wood_seat_collision.obj'
scratch=out/'independent-assets'
if scratch.exists(): shutil.rmtree(scratch)
shutil.copytree(assets,scratch)
shutil.copy2(repair,scratch/'wooden chair_0.obj')
phys.BASE=scratch
phys.RUN=out/'independent-checks'
phys.RUN.mkdir(parents=True,exist_ok=True)
z=.30026096410468267
rows=[]
for tag,delta in [('wood_center', (0.,0.)),('wood_x_minus2mm',(-.002,0.)),('wood_x_plus2mm',(.002,0.)),('wood_y_minus2mm',(0.,-.002)),('wood_y_plus2mm',(0.,.002))]:
    rows.append(phys.run_case(tag,198,'ring5','seat',delta,z_center=z))
rows.append(phys.run_case('white_unchanged',588,'ring5','seat',(0.,0.),z_center=None))

ring=trimesh.load(phys.RING5,force='mesh',process=False)
foot=ring.extents[:2]
white=trimesh.load(assets/'white plastic chair_0.obj',force='mesh',process=False)
wood=trimesh.load(repair,force='mesh',process=False)
white_report=diag.seat_measure(white,phys.center(588),foot,'white unchanged')
unsupported_report=diag.seat_measure(wood,np.array([1.3,1.3,0.]),foot,'unsupported synthetic anchor')
report=dict(canonical_collider_sha256=phys.sha(repair),bottle_collision_sha256=phys.sha(phys.RING5),
    physics=rows,white_geometry=dict(coverage=white_report['surface_ray_coverage'],total=white_report['surface_rays_total'],
       refusal_expected=white_report['surface_ray_coverage']/white_report['surface_rays_total']<.95),
    unsupported_refusal=dict(coverage=unsupported_report['surface_ray_coverage'],total=unsupported_report['surface_rays_total'],
       refusal_expected=unsupported_report['surface_ray_coverage']/unsupported_report['surface_rays_total']<.95))
(out/'independent_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
