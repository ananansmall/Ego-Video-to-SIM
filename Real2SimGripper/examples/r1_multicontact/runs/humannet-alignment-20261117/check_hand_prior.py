"""Smoke-check R1 hand mapping with a known nontrivial rotation and a missing row."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from hand_landmark_retarget import anatomical_wrist, apply_hand_prior

R=Rotation.from_euler("xyz",[.5,.2,-.7]).as_matrix()
wrist=np.tile([.05,.07,.34],(3,1))
middle=wrist+.08*R[:,0]
thumb=wrist+.04*R[:,1]+.01*R[:,0]
thumb[2]=wrist[2]
pad=np.tile(np.eye(4),(3,1,1))
pad[:,:3,3]=wrist
grip=np.full((3,2),.044)
expected,valid=anatomical_wrist(wrist,middle,thumb)
assert np.allclose(expected[:2],R) and valid.tolist()==[True,True,False]
tip1=wrist+.06*R[:,1]
tip2=tip1-.065*R[:,1]
tip2[1]+=2*R[:,1]
tip2[2]=np.nan
new,q,trace=apply_hand_prior(
    pad,grip,wrist,middle,thumb,tip1,tip2,np.eye(3),-.0031,
    [[0,.05],[0,.05]],[True,False,True],[True,True,True])
assert np.allclose(new[0,:3,:3],R)
assert np.array_equal(new[:, :3,3],pad[:,:3,3])
assert np.array_equal(new[1:],pad[1:])
assert np.allclose(q[:,0],[.03405,.05,.044])
assert trace["opening_clipped"].tolist()==[False,True,False]
print("R1 hand-prior smoke check passed")
