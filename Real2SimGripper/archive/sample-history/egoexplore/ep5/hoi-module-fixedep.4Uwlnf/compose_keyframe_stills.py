#!/usr/bin/env python3
import hashlib
import json
import subprocess
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

RUN = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf")
OUT = RUN / "render_keyframes_with_surfaces"
VIDEO = Path("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4")
FFMPEG = Path("/home/linzhengan/miniconda3/envs/sam3/bin/ffmpeg")
reader = imageio.get_reader(OUT / "four_views.mp4")
records = []
font = ImageFont.load_default()
for index, frame in enumerate((509, 600)):
    source_path = OUT / f"source_F{frame}.png"
    subprocess.run([
        str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-i", str(VIDEO),
        "-vf", f"select='eq(n,{frame})'", "-frames:v", "1", "-vsync", "0", str(source_path)
    ], check=True)
    source = Image.open(source_path).convert("RGB")
    sim = Image.fromarray(reader.get_data(index)).convert("RGB")
    source.thumbnail((850, sim.height))
    canvas = Image.new("RGB", (source.width + sim.width, sim.height), (24, 28, 33))
    source_y = (sim.height - source.height) // 2
    canvas.paste(source, (0, source_y))
    canvas.paste(sim, (source.width, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, source.width, 24), fill=(0, 0, 0))
    draw.text((8, 6), f"Source frame F{frame}", fill=(255, 255, 255), font=font)
    draw.rectangle((source.width, 0, source.width + 130, 24), fill=(0, 0, 0))
    draw.text((source.width + 8, 6), f"PhysX F{frame}", fill=(255, 255, 255), font=font)
    path = OUT / f"F{frame}_source_fourview.png"
    canvas.save(path)
    records.append({
        "source_frame": frame,
        "source_image": source_path.name,
        "four_view_index": index,
        "four_view_size": list(sim.size),
        "composite": path.name,
        "composite_size": list(canvas.size),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
    })
reader.close()
(OUT / "render_keyframes.json").write_text(json.dumps(records, indent=2) + "\n")
print(json.dumps(records, indent=2))

