"""Try a geometry-consistent station target from a successfully loaded probe."""
from pathlib import Path
import sys
import numpy as np
r=Path(__file__).resolve().parent
sys.path.insert(0,str(r.parents[2]))
import replay_multicontact as controller
old=controller.lead_stations
with np.load(r/"physics-preserve-rigid/contact_probe/multicontact_trace.npz") as data:
    pose=data["base_se2_target"].copy()

def use_successful_station(base_ref, source_frames, plans, fps, source_events=()):
    ret, phase=old(base_ref, source_frames, plans, fps, source_events)
    k=np.arange(len(ret))
    lead=max(1,round(.4*fps))
    for plan in plans:
        for win in plan.source_windows:
            for event in (win["acquired"], win["release_intent"]):
                if event is None:
                    continue
                j=int(np.searchsorted(source_frames,event))
                weight=np.clip(1.-np.maximum(j-lead//2-k,k-j)/lead,0.,1.)
                weight=weight*weight*(3-2*weight)
                ret += weight[:,None]*(pose[j]-ret)
    return ret,phase

controller.lead_stations=use_successful_station
controller.main()
