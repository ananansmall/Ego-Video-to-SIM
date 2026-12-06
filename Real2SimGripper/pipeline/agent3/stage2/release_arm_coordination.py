"""Opt-in command-side R1 wrist compensation for a planned release approach."""
import os
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class ReleaseArmCoordination:
    def __init__(self, joints, active, start):
        urdf = Path(__file__).resolve().parents[3] / "third_party/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf"
        if os.environ.get("R1_ASSET_DIR"):
            urdf = Path(os.environ["R1_ASSET_DIR"]) / "robot.urdf"
        self.model = pin.buildModelFromUrdf(str(urdf))
        self.data = self.model.createData()
        names = list(self.model.names)[1:]
        self.axes = np.array([names.index(joints[j].get_name()) for j in active])
        self.links = [self.model.getFrameId(n) for n in ("left_gripper_link", "right_gripper_link", "zed_link")]
        self.previous = start.copy()
        self.commands = []
        self.levels = []
        self.level = 0.
        self.started = False

    def command(self, nominal, base, object_world, remaining_s, dt, step_rad, peak):
        old = self.previous.copy()
        requested = np.clip(1. - remaining_s, 0., 1.)
        self.level += np.clip(requested - self.level, -dt, dt)
        self.started |= self.level > 0.
        if self.level > 0. or (self.levels and self.levels[-1] > 0.) or (
                self.commands and np.linalg.norm(old-self.last_nominal) > 1e-5):
            m = self.model
            q = pin.neutral(m)

            def poses(x):
                q[self.axes] = x
                pin.framesForwardKinematics(m, self.data, q)
                return [self.data.oMf[j].copy() for j in self.links]

            left, right, head = poses(nominal)
            point = Rotation.from_euler("z", -base[2]).apply(object_world - np.r_[base[:2], 0.])

            def off_axis(eye):
                direction = eye.actInv(point)
                return np.arctan2(np.linalg.norm(direction[:2]), direction[2])

            goal = max(0., off_axis(head) - self.level * np.deg2rad(10.))
            bound = np.minimum(step_rad, m.velocityLimit[self.axes] * dt / peak)
            lo = np.maximum(old - bound, m.lowerPositionLimit[self.axes])
            hi = np.minimum(old + bound, m.upperPositionLimit[self.axes])

            def residual(x):
                l, r, h = poses(x)
                return np.r_[pin.log6(left.inverse()*l).vector, pin.log6(right.inverse()*r).vector,
                             max(0., off_axis(h)-goal), .001*(x-nominal)]

            if self.level == 0.:
                result = np.clip(nominal, lo, hi)
            else:
                result = least_squares(residual, np.clip(old,lo,hi), bounds=(lo,hi), max_nfev=80).x
        else:
            result = nominal.copy()
        self.previous = result
        self.last_nominal = nominal.copy()
        self.commands.append(result.copy())
        self.levels.append(self.level)
        return old, result
