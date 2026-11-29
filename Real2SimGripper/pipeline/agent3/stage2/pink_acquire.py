"""Fixed-station Pink worker kept in a separate Python environment."""
import atexit
import json
import os
import subprocess
import sys

import numpy as np


class PinkIKWorker:
    def __init__(self, urdf, pad_offset, log_path):
        self.log = log_path.open("w")
        self.process = subprocess.Popen(
            [os.environ.get("PINK_PYTHON", sys.executable), "-I", "-u", __file__, str(urdf), str(pad_offset)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        self.closed = False
        atexit.register(self.close)

    def solve(self, *, frame, base, seed, position, rotation, dt, step_max_deg, warm):
        request = dict(frame=frame, base=np.asarray(base).tolist(), seed=np.asarray(seed).tolist(),
                       position=np.asarray(position).tolist(), rotation=np.asarray(rotation).tolist(),
                       dt=float(dt), step_max_deg=float(step_max_deg), warm=bool(warm))
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError as error:
            raise RuntimeError("Pink worker exited before responding. See pink_worker.log") from error
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Pink IK worker exited with status {self.process.poll()}")
        response = json.loads(line)
        if not response.get("ok"):
            raise RuntimeError(f"Pink IK failed at source frame {frame}: {response.get('error')}")
        solution = np.asarray(response["q"], float)
        if response.get("frame") != frame or solution.shape != (10,) or not np.isfinite(solution).all():
            raise RuntimeError("Pink worker returned an invalid joint solution")
        return solution

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()


def serve():
    import pink
    import pinocchio as pin
    from pink.limits import ConfigurationLimit, VelocityLimit
    from pink.tasks import FrameTask, PostureTask
    from scipy.spatial.transform import Rotation

    urdf, pad_offset = sys.argv[1:]
    model = pin.buildModelFromUrdf(urdf)
    names = [f"right_arm_joint{i}" for i in range(1, 7)] + [f"torso_joint{i}" for i in range(1, 5)]
    locked = [model.getJointId(n) for n in model.names[1:] if n not in names]
    model = pin.buildReducedModel(model, locked, pin.neutral(model))
    indices = np.array([model.joints[model.getJointId(n)].idx_q for n in names])
    link = "right_gripper_link"
    offset = pin.SE3(np.eye(3), np.array([float(pad_offset), 0.0, 0.0]))
    task = FrameTask(link, position_cost=10.0, orientation_cost=2.0, lm_damping=0.01)
    posture = PostureTask(cost=0.05)
    configuration = None

    def base_pose(base):
        return pin.SE3(Rotation.from_euler("z", base[2]).as_matrix(), np.r_[base[:2], 0.0])

    for line in sys.stdin:
        try:
            req = json.loads(line)
            dt = float(req["dt"])
            step_max_deg = float(req["step_max_deg"])
            ceiling = np.radians(step_max_deg) / dt
            velocity_limit = np.where(model.velocityLimit > 0, np.minimum(model.velocityLimit, ceiling), ceiling)
            limits = [ConfigurationLimit(model), VelocityLimit(model, velocity_limit)]
            if configuration is None or not req["warm"]:
                q = pin.neutral(model)
                q[indices] = np.clip(np.asarray(req["seed"], float), model.lowerPositionLimit[indices],
                                     model.upperPositionLimit[indices])
                configuration = pink.Configuration(model, model.createData(), q)
            previous = configuration.q.copy()
            station = base_pose(np.asarray(req["base"], float))
            desired = pin.SE3(np.asarray(req["rotation"], float), np.asarray(req["position"], float))
            task.set_target(station.inverse() * desired * offset.inverse())
            posture.set_target(previous)
            velocity = pink.solve_ik(configuration, [task, posture], dt, "daqp", limits=limits)
            configuration.integrate_inplace(velocity, dt)
            if np.any(np.abs(configuration.q - previous) > velocity_limit * dt + 1e-7):
                raise AssertionError("Pink step exceeded the shared joint step/URDF velocity limit")
            print(json.dumps({"ok": True, "frame": int(req["frame"]), "q": configuration.q[indices].tolist()}), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": repr(exc)}), flush=True)


if __name__ == "__main__":
    serve()
