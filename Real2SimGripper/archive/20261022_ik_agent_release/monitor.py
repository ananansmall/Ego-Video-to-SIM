import contextlib
import io
import json
from pathlib import Path
import time

last=None
while True:
    code=(Path(__file__).parent/'progress.py').read_text()
    buffer=io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            exec(code,{})
    except (json.JSONDecodeError,FileNotFoundError):
        time.sleep(2)
        continue
    current=buffer.getvalue()
    if current != last:
        print(current,flush=True)
        last=current
    if 'all_complete True' in current or 'final failed' in current:
        break
    time.sleep(10)
