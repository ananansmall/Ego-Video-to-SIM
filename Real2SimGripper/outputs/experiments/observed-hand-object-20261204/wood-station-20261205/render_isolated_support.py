import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import sapien.core as sapien

from pipeline.agent3.stage2.replay_multicontact import add_object, add_supports, resolved_supports, rg

package = Path(sys.argv[1])
directory = Path(sys.argv[2])
plan = json.loads((directory / "station-exact.json").read_text())
pose = np.array(plan["world_T_object_seat"])
g = json.loads((package / "geometry.json").read_text())
obj, support = plan["object_id"], plan["support_id"]
records = []
clips = []
for keep in (True, False):
    engine = sapien.Engine()
    scene = rg.setup_scene(engine, with_ground=False)
    mat = scene.create_physical_material(1., .9, 0.)
    if keep:
        single = resolved_supports(package, {support:g["supports"][support]})
        single[support]["visual_mesh"] = single[support]["collision_mesh"]
        add_supports(scene, single, mat, g.get("support_height_m", .045))
    body = add_object(scene, package, obj, g["objects"][obj], pose, mat)
    camera = scene.add_camera("seat", 480, 300, 0.80, .01, 10)
    camera.entity.set_pose(rg.look_at_pose(pose[:3,3]+[.48,-.75,.32], pose[:3,3]+[0,0,-.07]))
    frames = []
    for i in range(500 if keep else 25):
        scene.step()
        z = float(body.get_pose().p[2])
        impulse = 0.
        for c in scene.get_contacts():
            ids = [b.get_entity().get_name() for b in c.bodies]
            if obj in ids and support in ids:
                impulse += sum(max(0., (1 if ids[0]==obj else -1)*float(p.impulse[2])) for p in c.points)
        records.append((int(keep),i+1,(i+1)*scene.get_timestep(),z,impulse))
        # Early rows catch free fall; dense replay time labels show actual physics time.
        if (keep and i in np.linspace(0,499,25).astype(int)) or not keep:
            scene.update_render()
            camera.take_picture()
            rgb = np.clip(camera.get_picture("Color")[:,:,:3]*255,0,255).astype(np.uint8)
            frames.append((i+1, z, impulse, Image.fromarray(rgb)))
    clips.append(frames)
with (directory/"isolated-support.csv").open("w",newline="") as s:
    w=csv.writer(s,lineterminator="\n")
    w.writerow(("support_retained","physics_substep","time_s","bottle_z_m","support_impulse_ns"))
    w.writerows(records)
gif=[]
for a,b in zip(*clips,strict=True):
    canvas=Image.new("RGB",(964,330),"#192131")
    draw=ImageDraw.Draw(canvas)
    for col,(kind,(step,z,impulse,frame)) in enumerate(zip(("Wood collision retained","Wood collision removed"),(a,b))):
        x=2+480*col
        draw.text((x+6,7),f"{kind} | {step/250:.3f} s | z {1000*z:.1f} mm | impulse {impulse:.5f} Ns",fill="white")
        canvas.paste(frame,(x,26))
    gif.append(canvas)
gif[0].save(directory/"isolated-support.gif",save_all=True,append_images=gif[1:],
            duration=125,optimize=True,loop=0)
