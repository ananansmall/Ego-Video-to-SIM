import fcntl
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent/'results/ik_agent_20261022'
with (OUT/'ik16_noearly.json.lock').open('a') as handle:
    try:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        held = True
    else:
        held = False
assert held, 'Expected the live benchmark to hold its exclusive lock'
(OUT/'benchmark_lock_check.json').write_text(json.dumps({'exclusive_lock_held':held}))
print('PASS: live benchmark holds exclusive output lock; no duplicate evaluation started')
