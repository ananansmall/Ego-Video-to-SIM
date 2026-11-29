"""Export the calibrated static RGB-D surfaces of 456 as a textured scene."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from build_paired_scene import mask_at


def export_scene(map_path, calibration, mask_dir, video, out):
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(map_path)
    frames = data['source_frames']
    pts, rgb, confidence = (data[key] for key in ('points','rgb','confidence'))
    rotation = np.asarray(calibration['scene_rotation'])
    translation = np.asarray(calibration['scene_translation'])
    scale = calibration['scene_scale']
    selected = [0, 36, 83, 124, 159, 190, 230, 285, 299]
    height, width = pts.shape[1:3]
    tiles_x = 3
    tiles_y = int(np.ceil(len(selected)/tiles_x))
    atlas = Image.new('RGB',(tiles_x*width,tiles_y*height))
    vertices, faces, uv = [], [], []
    count = 0
    yy, xx = np.mgrid[0:height:4,0:width:4]
    grid = np.arange(yy.size).reshape(yy.shape)
    triangles = np.vstack((np.c_[grid[:-1,:-1].ravel(),grid[1:,:-1].ravel(),grid[:-1,1:].ravel()],
                           np.c_[grid[1:,1:].ravel(),grid[:-1,1:].ravel(),grid[1:,:-1].ravel()]))
    for k, frame in enumerate(selected):
        idx = int(np.searchsorted(frames, frame))
        if idx >= len(frames) or frames[idx] != frame:
            raise ValueError(f'F{frame} is absent from the calibrated map')
        mask = mask_at(mask_dir,frame,width,height)[yy,xx].ravel()
        point = scale*(pts[idx,yy,xx].reshape(-1,3)@rotation.T)+translation
        conf = confidence[idx,yy,xx].ravel()
        valid = (~mask & np.isfinite(point).all(1)&np.isfinite(conf)&(conf>=np.nanpercentile(conf,30))
                 &(point[:,2]>=-.04)&(point[:,2]<=2.3)&(np.linalg.norm(point[:,:2],axis=1)<2.7))
        candidate = triangles[valid[triangles].all(1)]
        edge = point[candidate]-point[np.roll(candidate,1,axis=1)]
        candidate = candidate[(np.linalg.norm(edge,axis=2)<.055).all(1)]
        used, inverse = np.unique(candidate,return_inverse=True)
        tile_x,tile_y=k%tiles_x,k//tiles_x
        pixel=rgb[idx]
        if pixel.max()<=1.:
            pixel=pixel*255.
        atlas.paste(Image.fromarray(np.uint8(pixel.clip(0,255))),(tile_x*width,tile_y*height))
        u=(xx.ravel()[used]+.5+tile_x*width)/atlas.width
        v=1.-(yy.ravel()[used]+.5+tile_y*height)/atlas.height
        vertices.append(point[used]); uv.append(np.c_[u,v]); faces.append(inverse.reshape(-1,3)+count)
        count+=len(used)
    material=trimesh.visual.material.SimpleMaterial(image=atlas)
    mesh=trimesh.Trimesh(np.vstack(vertices),np.vstack(faces),process=False,
                         visual=trimesh.visual.TextureVisuals(uv=np.vstack(uv),material=material))
    if len(mesh.faces)==0:
        raise ValueError('No valid static RGB-D surface triangles')
    mesh.export(out/'video_scene.glb')
    atlas.save(out/'video_scene_texture.png')
    obj = trimesh.exchange.obj.export_obj(mesh,include_normals=False,include_texture=True,return_texture=False)
    (out/'video_scene.obj').write_text(obj)
    digest=hashlib.sha256()
    with map_path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            digest.update(chunk)
    map_hash=digest.hexdigest()
    if calibration.get('map_sha256',map_hash)!=map_hash:
        raise ValueError('Scene calibration and RGB-D map have different fingerprints')
    report=dict(source_video=str(video),source_video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                map_sha256=map_hash,mapped_source_frames=selected,
                vertices=len(mesh.vertices),triangles=len(mesh.faces),
                provenance='calibrated ReplicateAnyScene VGGT-Omega RGB-D; dynamic pixels masked',
                collision_geometry='separate calibrated support geometry')
    (out/'video_scene.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map',type=Path)
    parser.add_argument('geometry',type=Path)
    parser.add_argument('mask_dir',type=Path)
    parser.add_argument('video',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    export_scene(a.map,json.loads(a.geometry.read_text()),a.mask_dir,a.video,a.output)
