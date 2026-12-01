"""Render the measured small-flask R1 run with the source RAS scene as visual geometry."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import trimesh
repo=Path.cwd()
sys.path.insert(0,str(repo/"examples/r1_multicontact"))
import render_multicontact as renderer
p=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve()
g=json.loads((p/"geometry.json").read_text())
native=Path(g["native_scene_glb"])
assert hashlib.sha256(native.read_bytes()).hexdigest()==g["native_scene_sha256"]
scene=trimesh.load(native,force="scene",process=False)
scene.delete_geometry([k for k,v in scene.geometry.items() if not isinstance(v,trimesh.Trimesh)])
M=np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1.]],float)
M[:3,:3]/=float(g["ras_units_per_meter"])
scene.apply_transform(M)
backdrop=out/"native_context_metric.glb"
scene.export(backdrop)
(out/"render_manifest.json").write_text(json.dumps(dict(scope="Measured body states. Native GLB background visual only; local floor, bench and flask are physical.",
    native_geometry_count=len(scene.geometry),valid_scene_sha256=g["native_scene_sha256"],
    native_to_metric=M.tolist()),indent=2)+"\n")
base=renderer.add_supports
def with_scene(sim,support,mat,h):
    base(sim,support,mat,h)
    b=sim.create_actor_builder()
    b.add_visual_from_file(str(backdrop))
    b.build_static(name="ep4_native_context")
renderer.add_supports=with_scene
renderer.render(p,out)

