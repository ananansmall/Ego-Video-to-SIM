import numpy as np, sys
for x in sys.argv[1:]:
    with np.load(x+'/exec_trace.npz') as t:
        print(x)
        for k in (62,66,69,71,77,80,85,100):
            p=t['actual_pad'][k]
            print(k, 'p',p[:3,3].round(4),'jaw axis',p[:3,1].round(3),'object in pad', (p[:3,:3].T@(t['actual_object'][k,:3,3]-p[:3,3])).round(4))
