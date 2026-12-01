import numpy as np, sys
from pathlib import Path
def pitch(q): return np.cumsum(q * [1,1,-1],axis=-1)
for p in map(Path,sys.argv[1:]):
    t=np.load(p/'exec_trace.npz')
    a=np.load(p/'ik_plan.npz')
    actual=np.degrees(pitch(t['q_actual'][:,t['arm_joint_indices'][6:9]]))
    planned=np.degrees(pitch(a['arm_joint_targets'][:,6:9]))
    print(p.name, 'peaks', np.argmax(abs(actual),axis=0), np.max(abs(actual),axis=0))
    for f in np.flatnonzero((np.abs(actual)>[11.7,15.8,17.5]).any(axis=1)):
        print(f, actual[f].round(2), planned[f].round(2))
