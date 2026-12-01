"""Try a clearance-checked, local rotation at stalled support transfer."""
from pathlib import Path
import sys

runner=Path("examples/456483158-mobile-grasp/scene_agile/replay_paired_scene.py").resolve()
sys.path.insert(0,str(runner.parent))
source=runner.read_text()
def replace(a,b):
    global source
    assert source.count(a)==1
    source=source.replace(a,b,1)

replace("    descent=[]\n","    descent=[]\n    roll_probe = None\n")
replace("            b=base[seat_index]\n","""            b=(joint_state[i-1,planar]-planar_offset if roll_probe is not None and planar
               else base[seat_index])
""")
replace("                w_pos=100.,w_ori=8.,w_posture=.10,w_limit=.5,base_range=.0002,yaw_max=.0002,","                w_pos=100.,w_ori=(35. if roll_probe is not None else 8.),w_posture=.10,w_limit=.5,base_range=.0002,yaw_max=.0002,")
anchor="                if (i-seat_index)%2==0 and bilateral[i-1]>0 and chair_vertical[i-1]<chair_threshold[i-1]:"
replace(anchor,"""                if (roll_probe is None and bilateral[i-1]==steps[i-1]
                    and nominal_seat[2,3]-seat_pad[2,3]>=.020-1e-8
                    and chair_vertical[i-1]<chair_threshold[i-1]):
                    A=actual_pad[i-1].copy()
                    O=actual_object[i-1]
                    lock=np.linalg.solve(A,O)
                    V=vertices@lock[:3,:3].T+lock[:3,3]
                    gap0=A[2,3]+np.min(V@A[2,:3])-chair_z
                    if 0 < gap0 <= .010:
                        az=np.arange(0.,2*np.pi,np.pi/36)
                        axes=np.c_[np.cos(az),np.sin(az),np.zeros_like(az)]
                        degrees=np.arange(1.,16.)
                        candidates=(np.radians(degrees[:,None,None])*axes[None,:,:]).reshape(-1,3)
                        m=Rotation.from_rotvec(candidates).as_matrix() @ A[:3,:3]
                        z=m[:,2]
                        gap=A[2,3]+np.min(V@z.T,axis=0)-chair_z
                        clearance=A[2,3]-chair_z-np.abs(z)@np.array([.030,.005,.020])-abs(z[:,1])*.049
                        usable=np.flatnonzero((gap<=-.0003)&(clearance>=.0015))
                        if len(usable):
                            j=int(usable[0])
                            roll_probe=(i,A,candidates[j])
                            seat_q=joint_state[i-1,arm].copy()
                            print('Measured support roll',dict(row=i,predicted_gap_mm=1000*gap[j],
                                  predicted_clearance_mm=1000*clearance[j],rotation_deg=np.degrees(np.linalg.norm(candidates[j]))),flush=True)
                if roll_probe is not None:
                    start_roll,A,axis_angle=roll_probe
                    ticks=max(1,int(round(.45*fps)))
                    u=min(1.,(i-start_roll)/ticks)
                    u=u*u*(3-2*u)
                    if i-start_roll <= ticks:
                        seat_pad=A.copy()
                        seat_pad[:3,:3]=Rotation.from_rotvec(u*axis_angle).as_matrix()@A[:3,:3]
                        if i>start_roll:
                            seat_q=solve_seat(seat_pad,seat_q)
                elif (i-seat_index)%2==0 and bilateral[i-1]>0 and chair_vertical[i-1]<chair_threshold[i-1]:""")
exec(compile(source,str(runner),"exec"),{"__file__":str(runner),"__name__":"__main__"})

