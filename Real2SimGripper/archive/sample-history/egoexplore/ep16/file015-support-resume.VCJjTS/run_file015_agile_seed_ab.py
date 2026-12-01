"""Launch a single-variable seed A/B beside the completed native diagnostic."""
import json
import os
from pathlib import Path
import subprocess
import sys

attempt, output = map(Path, sys.argv[1:])
agile = Path("/cto_studio/linzhengan/mano_ws/AGILE")
output.mkdir(parents=True, exist_ok=False)
driver = attempt / "refine_agile_windows.py"
script = driver.read_text()
line = "        depth_seed = pair_scale * old_center[2] + correction\n"
if script.count(line) != 1:
    raise ValueError("The frozen native driver does not contain the expected initializer")
private = output / driver.name
private.write_text(script.replace(line, "        depth_seed = pair_scale * old_center[2]\n"))
compile(private.read_text(), str(private), "exec")
repo = attempt.parents[3]
command = ["/home/linzhengan/miniconda3/envs/agile-optim/bin/python", "-u", str(private),
           "--map", str(repo / "examples/egoexplore/ep16/paired-followup/dense_map/ras_dense_merged.npz"),
           "--geometry", str(attempt / "seed_aligned/geometry.json"), "--seed-aligned", str(attempt / "seed_aligned"),
           "--config", str(attempt / "config_ep16.json"), "--windows", str(attempt / "windows_entry.json"),
           "--frames-map", str(attempt / "frames_map.json"), "--output", str(output / "optimization")]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="3", PYTHONPATH=str(agile), HF_HUB_OFFLINE="1")
with (output / "agile.log").open("x") as log:
    process = subprocess.Popen(command, cwd=agile, env=env, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(output / "run.json").write_text(json.dumps(dict(pid=process.pid, cmd=command, cwd=str(agile),
                                               cuda_visible_devices=env["CUDA_VISIBLE_DEVICES"]), indent=2) + "\n")
print(process.pid)
