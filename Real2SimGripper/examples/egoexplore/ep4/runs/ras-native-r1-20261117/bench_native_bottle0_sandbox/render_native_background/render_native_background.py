"""Replay the recorded ep4 bench sandbox with the original RAS visual background."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

repo = Path.cwd()
sys.path.insert(0,str(repo/"examples/r1_multicontact"))
import render_multicontact as renderer

package=Path(sys.argv[1]).resolve()
output=Path(sys.argv[2]).resolve()
geometry=json.loads((package/"geometry.json").read_text())
native=Path(geometry["native_scene_glb"])
assert hashlib.sha256(native.read_bytes()).hexdigest()==geometry["native_scene_sha256"]
background=trimesh.load(str(native),force="scene",process=False)
mesh_key=background.graph["bottle_0"][1]
omit=[name for name, mesh in background.geometry.items()
      if name==mesh_key or not isinstance(mesh,trimesh.Trimesh)]
background.delete_geometry(omit)
background.apply_transform(np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]]))
background_file=output/"native_visual_z_up.glb"
background.export(background_file)
(output/"native_visual_manifest.json").write_text(json.dumps({
  "source_glb":str(native),"source_glb_sha256":geometry["native_scene_sha256"],
  "native_visual_tri_meshes":len(background.geometry),"removed_geometries":omit,
  "scope":"Static visual background only. Robot, object and contacts are from the same existing bench sandbox trace. Native background objects are not colliders."
},indent=2)+"\n")
add_fixture=renderer.add_supports
def add_supports_and_native_visual(scene,supports,material,height):
    add_fixture(scene,supports,material,height)
    builder=scene.create_actor_builder()
    builder.add_visual_from_file(str(background_file))
    builder.build_static(name="native_ep4_background")
renderer.add_supports=add_supports_and_native_visual
renderer.render(package,output)

