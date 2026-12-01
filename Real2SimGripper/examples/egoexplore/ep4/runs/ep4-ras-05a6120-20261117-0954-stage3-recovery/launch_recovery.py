#!/usr/bin/env python3
import json, os, subprocess, time
from pathlib import Path

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954-stage3-recovery")
REPO = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene")
ORIGINAL = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954")
env = os.environ.copy()
env.update(json.load(open(ORIGINAL/"launch.json", encoding="utf-8"))["environment_overrides"])
env["PYTHONPATH"] = str(REPO) + ":" + env.get("PYTHONPATH", "")
env["CUDA_VISIBLE_DEVICES"] = ""
env["PYTHONUNBUFFERED"] = "1"
argv = [env["CONDA_PREFIX"]+"/bin/python", "-u", str(ROOT/"recover_stage3.py"), "--run"]
log = open(ROOT/"driver.log", "ab", buffering=0)
p = subprocess.Popen(argv, cwd=str(REPO), env=env, stdin=subprocess.DEVNULL,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
meta = {
    "pid": p.pid,
    "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "argv": argv,
    "cwd": str(REPO),
    "output": str(ROOT/"ras"),
    "source_run": str(ORIGINAL),
    "physical_gpus_for_workers": [3, 4],
    "stage1_stage2": "reused from original run cache",
    "source_git_head": "05a6120",
}
tmp = ROOT/"launch_recovery.json.tmp"
tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
os.replace(tmp, ROOT/"launch_recovery.json")
(ROOT/"pid").write_text(str(p.pid)+"\n", encoding="utf-8")
print(p.pid)

