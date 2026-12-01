from pathlib import Path
import os
import subprocess
import sys

dev, source, work = map(Path, sys.argv[1:])
overlay = dev/'patch_ras_overlay.py'
fixed = '/cto_studio/linzhengan/mano_ws/do-as-i-do/reconstruction/modules/sam3/assets/bpe_simple_vocab_16e6.txt.gz'
script = overlay.read_text()
line = f"src=src.replace('./sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz', {fixed!r})"
if line not in script:
    script = script.replace('p.write_text(src)', line+'\np.write_text(src)', 1)
    overlay.write_text(script)
output=dev/'ras-output-v3'
log=dev/'ras-mainv3-v3.log'
with log.open('xb') as stream:
    child=subprocess.Popen(['bash',str(dev/'launch_cached_ras.sh'),str(source),str(output),str(dev),
                           str(work/'ras_raw.npz'),'/cto_studio/linzhengan/3d_ws/456483158.mp4',
                           '/cto_studio/linzhengan/3d_ws/models/Qwen3.8-27B'],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='7', LIDRA_SKIP_INIT='1'),
        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
print(child.pid, log)
