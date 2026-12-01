from pathlib import Path
import json,os,subprocess
r=Path.cwd()/"examples/egoexplore/ep4/runs"
settings=json.loads((r/"ep4-ras-05a6120-20261117-0954/launch.json").read_text())["environment_overrides"]
p=r/"source-small-flask-20261117"/"asset"
e=os.environ.copy()
e.update(settings,CUDA_VISIBLE_DEVICES="0",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONUNBUFFERED="1")
subprocess.run([e["CONDA_PREFIX"]+"/bin/python",str(p/"reconstruct_same_frame_sam3d.py"),str(p/"depth_seed_530")],env=e,check=True)

