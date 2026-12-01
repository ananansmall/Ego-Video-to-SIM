import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd()/"scripts"))
from large_range_track import progressive_motion_residual, solve_wbc_track

class AnalyticRobot:
    def set_root_pose(self, pose):
        self.pose = pose

def fk(robot, side, indices, q):
    base = robot.pose
    p = np.r_[np.asarray(base[:2])+.1*q[:2], q[2]+.3*q[6]]
    yaw = base[2] + q[3]
    c, s = np.cos(yaw), np.sin(yaw)
    return p, np.array([[c,-s,0],[s,c,0],[0,0,1.]])

x = np.array([0., .01, .03, .047, .068])
t = np.column_stack((x,.005*np.sin(np.arange(len(x))),np.linspace(0.,.01,len(x))))
r = progressive_motion_residual(np.array([.2,.5,1.]), .5)
assert np.all(np.diff(r/np.array([.2,.5,1.])) > 0)
for enabled in (False, True):
    base, arm, pe, oe = solve_wbc_track(AnalyticRobot(), "right", list(range(10)), np.tile([-1.,1.],(10,1)),
        x, np.zeros(len(x)), [(p,np.eye(3)) for p in t], t, lambda *p: p, fk,
        w_pos=42, w_ori=4, w_bcont=4, w_cont=1.5, w_posture=.15,
        n_local=0,n_rand=0,max_nfev=30, ref_yaw=np.zeros(len(x)),
        optimize_continuity=True, acceleration_weight=.5, yaw_step_max=3.,
        base_step_max=.025, joint_step_max=10., torso_pitch=np.deg2rad([9,11,13]),
        initial_seed=np.zeros(13), progressive_body_motion=enabled)
    assert np.isfinite(arm).all() and pe.max()<10
    assert np.linalg.norm(np.diff(base[:,:2],axis=0),axis=1).max() <= .025+1e-8
print("WBC linear and progressive solves pass pose and planar step checks")
