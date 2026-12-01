import importlib.util, sys
from pathlib import Path
p=Path(sys.argv[1])
spec=importlib.util.spec_from_file_location('probe_sam3d_notebook',p)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
print('SAM3D notebook inference import passed',flush=True)
