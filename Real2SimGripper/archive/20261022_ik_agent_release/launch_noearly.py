import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results/ik_agent_20261022'
marker = OUT/'noearly_runtime_context.json'
assert not marker.exists() and not (OUT/'ik16_noearly.json').exists()
log = (OUT/'ik16_noearly_parallel.log').open('w')
env = dict(os.environ,CUDA_VISIBLE_DEVICES='1')
proc = subprocess.Popen([sys.executable,'-u','scripts/analysis/ik_benchmark.py',
    '--seeds','16','--no-early-stop','--output',str(OUT/'ik16_noearly.json')],
    cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
    start_new_session=True)
marker.write_text(json.dumps(dict(pid=proc.pid,started_unix=time.time(),
    concurrency='Independent process alongside coordinate control after both VLM arms and accurate replay completed',
    purpose='Compare cost threshold reachability and physical fidelity; elapsed difference is not a causal speed comparison',
    duplicate_prevention='fcntl.flock plus exact completed-report identity check'),indent=2))
print('Started independent no-early-stop baseline PID',proc.pid)
