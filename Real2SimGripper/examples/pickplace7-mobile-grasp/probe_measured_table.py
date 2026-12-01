from pathlib import Path
from types import SimpleNamespace
import numpy as np
from prepare_pickplace7 import measured_table
d=Path(__file__).resolve().parent
ras=next(x.parent for x in d.glob('ras_mainv3_7*/coordinate_alignment.json'))
m=d/'ras_map/ras_raw.npz'
with np.load(m) as data:
    ids=data['source_frames']
mesh,evidence=measured_table(SimpleNamespace(ras=ras,map=m),ids,.52,np.diag([-1.,1.,1.]))
print('table',mesh.bounds,mesh.vertices.shape,mesh.faces.shape,evidence)
