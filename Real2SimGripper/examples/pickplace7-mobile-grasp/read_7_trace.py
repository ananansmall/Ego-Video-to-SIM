from pathlib import Path
import csv,sys,numpy as np
p=Path(sys.argv[1])
with np.load(p/'exec_trace.npz') as t:
    with (p/'physics_frames.csv').open() as f:
        hits=np.array([int(r['robot_furniture_substeps']) for r in csv.DictReader(f)])
    pitch=np.degrees(np.cumsum(t['q_actual'][:,t['arm_joint_indices'][6:9]]*[1,1,-1],axis=1))
    print('collisions',np.flatnonzero(hits),'pitch peaks',np.argmax(abs(pitch),axis=0),np.max(abs(pitch),axis=0))
    for k in range(88,113):
        print(k,t['bilateral'][k],hits[k],round(t['chair_vertical_impulse'][k],5),round(t['chair_load_threshold'][k],5),
              round(t['actual_object'][k,2,3],4),round(t['actual_pad'][k,2,3],4),round(t['target_pad'][k,2,3],4),pitch[k].round(2))
