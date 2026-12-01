from argparse import Namespace
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from prepare_full_scene import prepare,sha256

production, dev = map(Path, sys.argv[1:])
frozen = production/'finish-full.qHL9Je'
video = production.parents[2]/'examples/456483158.mp4'
raw = production/'ras_raw.npz'
meta = json.loads((frozen/'refined/geometry.json').read_text())
R = np.array(meta['scene_rotation'])
T = np.eye(4)
T[:3, :3] = meta['scene_scale']*R@np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
T[:3, 3] = meta['scene_translation']
fixture = dev/'synthetic_fixture_v4'
(fixture/'extrinsics').mkdir(parents=True)
scene = trimesh.Scene()
for name, data in meta['supports'].items():
    P=np.eye(4)
    P[:3,:3]=Rotation.from_euler('z',data['yaw']).as_matrix()
    P[:3,3]=np.array(data['center'])-[0,0,.0225]
    mesh=trimesh.creation.box(extents=np.r_[2*np.array(data['half_extents']),.045])
    scene.add_geometry(mesh.apply_transform(np.linalg.inv(T)@P),node_name=name)
glb = fixture/'final_scene.glb'
scene.export(glb)
with np.load(raw) as data:
    ext, frames = data['w2c'], data['source_frames']
for i,(e,f) in enumerate(zip(ext,frames,strict=True)):
    np.savetxt(fixture/'extrinsics'/f'{i}.txt',e)
(fixture/'source_manifest.json').write_text(json.dumps(dict(source_sha256=sha256(video), final_scene_sha256=sha256(glb),
        extrinsic_source_frames=frames.tolist(),support_nodes={'table':['table'],'chair':['chair']}, dynamic_nodes=[])))
output = dev/'synthetic_adapter_v4'
prepare(Namespace(ras=fixture, video=video, map=raw, frozen=frozen, output=output))
assert sha256(frozen/'refined/paired_targets.npz') == sha256(output/'refined/paired_targets.npz')
src = production/'replay_paired_scene.py'
ns = {'__file__': str(src), '__name__': 'adapter_smoke'}
exec(compile((dev/'replay_paired_scene.py').read_text(),str(src),'exec'), ns)
build = ns['build_scene']
scene, robot, mat = build(meta['supports'], scene_meshes=output/'scene_assets')
for name in ('table','chair'):
    actor=next(e for e in scene.entities if e.name == name)
    assert any('TriangleMesh' in type(shape).__name__
               for body in actor.components if hasattr(body,'get_collision_shapes')
               for shape in body.get_collision_shapes())
builder=scene.create_actor_builder()
builder.add_visual_from_file(str(output/'scene_assets/final_scene_world.glb'))
builder.build_static(name='same_video_scene')
print('Synthetic fixture: registered camera transform, real triangle colliders, SAPIEN GLB importer and byte-exact frozen pair passed.')
