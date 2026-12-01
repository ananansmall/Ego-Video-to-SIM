#!/usr/bin/env python3
from pathlib import Path
"""Isolated SAPIEN contact smoke with the existing diagnostic flask mesh."""
import json
import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation
from cycle_gate import ReleaseGate

ROOT = Path(__file__).resolve().parents[5]
MESH = ROOT / "examples/r1_multicontact/diagnostic-fixture/case_collision.obj"
MASS = .08
DT = 1 / 250
CLEARANCE_M = .02

def actor(scene, name, mode, half=None, mesh=None, mass=None):
    builder = scene.create_actor_builder()
    builder.set_physx_body_type(mode)
    if half is not None:
        builder.add_box_collision(half_size=half)
    if mesh is not None:
        builder.add_convex_collision_from_file(str(mesh))
    a = builder.build(name=name)
    if mass is not None:
        for c in a.get_components():
            if hasattr(c, "mass"):
                c.mass = mass
    return a

def run(no_support=False):
    scene = sapien.Scene()
    scene.set_timestep(DT)
    support = actor(scene, "bench", "static", half=[.08, .08, .0225])
    support.set_pose(sapien.Pose([0, 0, -.0225 if not no_support else -.25]))
    R = np.array([[-1., 0, 0], [0, 0, 1.], [0, 1., 0]])
    quat = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
    obj = actor(scene, "flask", "dynamic", mesh=MESH, mass=MASS)
    obj.set_pose(sapien.Pose([0, 0, .02885 if not no_support else .22885], quat))
    dynamic = next(c for c in obj.get_components() if hasattr(c, "get_linear_velocity"))
    fingers = [actor(scene, "finger_left", "kinematic", half=[.004, .025, .021]),
               actor(scene, "finger_right", "kinematic", half=[.004, .025, .021])]
    gate = ReleaseGate(stable_frames=3)
    seen = {f"finger_{side}": False for side in ("left", "right")}
    support_impulses=[]; bilateral=[]; authorized=[]; clear=[]; measured=[]
    positions=[]; linear_speeds=[]; angular_speeds=[]
    clear_events=[]; regrasp_events=[]; previous_desired=.04; withdrawal_seen=False
    baseline = None
    n = 10 if no_support else 37
    # Two state/open requests with a measured close and withdrawal between them.
    for i in range(n):
        if no_support:
            state, desired = (0, .04) if i == 0 else (1, .14)
        elif i == 0:
            state, desired = 0, .04
        elif i < 9:
            state, desired = 1, .14
        elif i < 16:
            state, desired = 2, .04
        elif i < 27:
            state, desired = 3, .14
        else:
            state, desired = 4, .04
        permit = bool(authorized[-1]) if authorized else False
        requested_open = desired > (measured[-1] if measured else .04)
        commanded = desired if not requested_open or permit else (measured[-1] if measured else .04)
        # Opening is a five-step kinematic withdrawal after the gate permits it.
        if no_support or commanded < .09:
            x = .0193
        elif i < 9:
            x = .0193 + min(1., max(0., (i-3)/5))*(.08-.0193)
        elif i < 20:
            x = .0193
        elif i < 27:
            x = .0193 + min(1., max(0., (i-19)/5))*(.08-.0193)
        else:
            x = .0193
        for a, sign in zip(fingers, (-1, 1)):
            a.set_pose(sapien.Pose([sign*x, 0, .029 if not no_support else .229]))
        scene.step()
        positions.append(obj.get_pose().p.copy())
        linear_speeds.append(float(np.linalg.norm(dynamic.get_linear_velocity())))
        angular_speeds.append(float(np.linalg.norm(dynamic.get_angular_velocity())))
        load=0.; contacts=set()
        for c in scene.get_contacts():
            names={b.get_entity().get_name() for b in c.bodies}
            if "flask" in names:
                if "bench" in names:
                    load += sum(abs(float(pt.impulse[2])) for pt in c.points if abs(float(pt.normal[2])) > .8)
                contacts |= names & {"finger_left", "finger_right"}
        both={"finger_left", "finger_right"} <= contacts
        width=2*x
        distance=float(np.linalg.norm(np.array([x,0,.029])-obj.get_pose().p))
        measured.append(width); support_impulses.append(load); bilateral.append(both)
        if authorized and authorized[-1] and baseline is None:
            baseline=distance
        # Clear requires both physical contacts gone and actual pad/object separation growth.
        cleared=bool(authorized and authorized[-1] and not contacts and baseline is not None and distance >= baseline+CLEARANCE_M)
        allow=gate.update(i,state,desired,"bench",load,.25*MASS*9.81*DT,both,cleared)
        authorized.append(allow); clear.append(cleared)
        if cleared:
            clear_events.append(i)
            withdrawal_seen=True
        elif (withdrawal_seen and both and desired<previous_desired and width<=.05):
            regrasp_events.append(i)
            withdrawal_seen=False
        previous_desired=desired
    supported=np.asarray(support_impulses)>0
    settled=supported & (np.asarray(linear_speeds)<.01) & (np.asarray(angular_speeds)<.1)
    xy=np.asarray(positions)[:,:2]
    return dict(no_support=no_support, support_impulse_max=float(max(support_impulses)),
        supported_frames=int(supported.sum()), supported_bilateral_frames=sum(bool(a and b) for a,b in zip(support_impulses,bilateral)),
        supported_settled_frames=int(settled.sum()),
        max_supported_speed_m_s=float(max((v for v,ok in zip(linear_speeds,supported) if ok),default=0.)),
        max_planar_drift_m=float(np.linalg.norm(xy-xy[0],axis=1).max()),
        authorized_frames=sum(authorized), first_authorized=next((i for i,x in enumerate(authorized) if x),None),
        clearance_frames=len(clear_events), clearance_indices=clear_events,
        regrasp_frames=regrasp_events)

if __name__ == "__main__":
    positive=run(False); negative=run(True)
    assert positive["support_impulse_max"] > 0 and positive["supported_bilateral_frames"] >= 3
    assert positive["authorized_frames"] > 0 and positive["clearance_frames"] >= 2
    assert len(positive["regrasp_frames"]) >= 2
    assert negative["support_impulse_max"] == 0 and negative["authorized_frames"] == 0
    print(json.dumps({"fixture":"existing diagnostic flask collision mesh; corrected isolated mass/placement; kinematic bilateral pads", "positive":positive, "no_support":negative},indent=2))
