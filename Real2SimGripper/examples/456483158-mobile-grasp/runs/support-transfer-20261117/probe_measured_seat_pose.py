"""Probe a reachable seat target centered on the measured held object."""
from pathlib import Path
import sys

runner = Path("examples/456483158-mobile-grasp/scene_agile/replay_paired_scene.py").resolve()
sys.path.insert(0,str(runner.parent))
source=runner.read_text()
start="""                if (i-seat_index)%2==0 and bilateral[i-1]>0 and chair_vertical[i-1]<chair_threshold[i-1]:"""
assert source.count(start)==1
source=source.replace(start,"""                if i == seat_index:
                    anchor_pad = actual_pad[i-1].copy()
                    O = actual_object[i-1]
                    lock = np.linalg.solve(anchor_pad,O)
                    V = vertices @ lock[:3,:3].T + lock[:3,3]
                    az = np.arange(0,2*np.pi,np.pi/18)
                    axes = np.c_[np.cos(az),np.sin(az),np.zeros_like(az)]
                    rotates = np.arange(0.,16.)
                    R = Rotation.from_rotvec((np.radians(rotates[:,None,None])*axes[None,:,:]).reshape(-1,3)).as_matrix()
                    R = R @ anchor_pad[:3,:3]
                    z = R[:,2]
                    lower = np.min(V@z.T,axis=0)
                    margin = -lower - np.abs(z) @ np.array([.030,.005,.020]) - np.abs(z[:,1])*.049
                    safe = np.flatnonzero(margin >= .006)
                    selected = int(safe[0]) if len(safe) else 0
                    local_goal = anchor_pad.copy()
                    local_goal[:3,:3] = R[selected]
                    local_goal[:3,3] = O[:3,3] - R[selected]@lock[:3,3]
                    gap = max(0.,local_goal[2,3]+lower[selected]-chair_z)
                    local_goal[2,3] -= max(0.,gap-.012)
                    seat_q = joint_state[i-1,arm].copy()
                    local_ticks = max(1, int(round(.4*fps)))
                    local_R = Rotation.from_matrix(local_goal[:3,:3]@anchor_pad[:3,:3].T).as_rotvec()
                    nominal_seat = local_goal.copy()
                    print('Measured seat goal',dict(angle_deg=float(np.degrees(np.linalg.norm(local_R))), predicted_finger_margin_mm=float(1000*margin[selected]), approach_gap_mm=1000*gap),flush=True)
                if i-seat_index <= local_ticks:
                    u = (i-seat_index)/local_ticks
                    u = u*u*(3-2*u)
                    seat_pad = anchor_pad.copy()
                    seat_pad[:3,:3] = Rotation.from_rotvec(u*local_R).as_matrix()@anchor_pad[:3,:3]
                    seat_pad[:3,3] += u*(local_goal[:3,3]-anchor_pad[:3,3])
                    if i>seat_index:
                        seat_q = solve_seat(seat_pad,seat_q)
                elif (i-seat_index)%2==0 and bilateral[i-1]>0 and chair_vertical[i-1]<chair_threshold[i-1]:""")
exec(compile(source,str(runner),"exec"),{"__file__":str(runner),"__name__":"__main__"})

