"""Replay the frozen pair with an experimental contact-guided closing bias."""
from pathlib import Path
import sys

runner = Path("examples/456483158-mobile-grasp/scene_agile/replay_paired_scene.py").resolve()
sys.path.insert(0,str(runner.parent))
source = runner.read_text()
anchor = """                if (i-seat_index)%2==0 and bilateral[i-1]>0 and chair_vertical[i-1]<chair_threshold[i-1]:"""
assert source.count(anchor)==1
source = source.replace(anchor, """                # Preserve a fraction of the steady carry preload through the seat phase.
                if i == seat_index:
                    hist = np.arange(max(0,i-int(round(fps/3))),i)
                    hist = hist[bilateral[hist] == steps[hist]]
                    hold_nominal = gripper_target.copy()
                    hold_floor = np.maximum([joints[j].get_limits()[0,0] for j in fingers],
                                            hold_nominal-np.maximum(0,joint_state[i-1,fingers]-hold_nominal))
                    hold_force = (.5*np.median(impulses[hist,:2]*250/steps[hist,None],axis=0)
                                  if len(hist) else np.zeros(2))
                elif bilateral[i-1]>0 and furniture[i-1]==0 and chair_vertical[i-1]<chair_threshold[i-1]:
                    force = impulses[i-1,:2]*250/steps[i-1]
                    deficit = np.maximum(0,hold_force-force)
                    adjustment = np.minimum(deficit/4000.,.010/fps)
                    gripper_target = np.maximum(hold_floor, np.minimum(gripper_target,issued_grip[i-1]-adjustment))
                else:
                    gripper_target = np.minimum(gripper_target,issued_grip[i-1])
"""+anchor)
exec(compile(source,str(runner),"exec"), {"__file__":str(runner),"__name__":"__main__"})

