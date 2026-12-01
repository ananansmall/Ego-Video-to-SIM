import numpy as np, sys
from pathlib import Path
for path in sys.argv[1:]:
    t=np.load(Path(path)/'exec_trace.npz')
    for f in (65,68,72,77,81,86,90,91,95,98,102,110,119,125,132,138,146):
        p=t['actual_pad'][f]
        tar=t['target_pad'][f]
        print(f,'actual/target',p[:3,3].round(3),tar[:3,3].round(3),'basis actual',p[:3,[0,2]].T.round(3).tolist())
