import numpy as np
import sys
from pathlib import Path
for name in sys.argv[1:]:
    with np.load(Path(name)/'exec_trace.npz') as t:
        print(name)
        for i in (66,70,71,76,80,90,98,105,110,115,119,120,121,122,123,124,126,129,140,180,194,217,244):
            print(i,t['bilateral'][i], t['contact_impulses'][i].round(3), t['actual_object'][i,:3,3].round(4),np.round(np.linalg.norm(t['target_pad'][i,:3,3]-t['actual_pad'][i,:3,3])*1000,1))
