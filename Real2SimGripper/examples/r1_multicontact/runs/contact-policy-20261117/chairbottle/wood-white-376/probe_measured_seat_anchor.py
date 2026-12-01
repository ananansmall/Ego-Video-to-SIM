"""Placement probe using the steady in-air grasp read back before destination support."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

r=Path(__file__).resolve().parent
sys.path.insert(0,str(r.parents[3]))
import replay_multicontact as controller
old=controller.contact_plan
data=np.load(r/"replay-seat-wait/multicontact_trace.npz")
pair=np.load(r/"package/paired_targets.npz")
applied=False

def measured_seat(frames, target_pad, target_object, width, observed, *evidence):
    global applied
    plan=old(frames,target_pad,target_object,width,observed,*evidence)
    if applied:
        return plan
    applied=True
    for win in plan.source_windows:
        f=win["release_intent"]
        if f is None:
            continue
        end=int(np.searchsorted(frames,f))
        dest=pair["support_ids"][end]
        if not dest:
            continue
        load=data["support_impulse_by_name"][list(data["support_names"]).index(dest)]
        before=np.flatnonzero((np.arange(len(load)) < end) & (load>1e-4))
        if not len(before):
            continue
        contact=int(before[0])
        samples=np.arange(max(0, contact-12), contact)
        good=(data["bilateral_substeps"][samples]>=.6*data["physics_substeps"][samples])
        samples=samples[good]
        if len(samples)<3:
            continue
        relative=np.linalg.inv(data["actual_object"][samples]) @ data["actual_pad"][samples]
        anchor=np.eye(4)
        anchor[:3,3]=np.median(relative[:,:3,3],0)
        anchor[:3,:3]=Rotation.from_matrix(relative[:,:3,:3]).mean().as_matrix()
        start=max(int(np.searchsorted(frames,win["lifted"])),contact-22)
        selected=np.arange(start,end)
        w=np.clip((selected-start)/max(1,contact-start-5),0,1)
        w=w*w*(3-2*w)
        intended=target_object[selected] @ anchor
        source_R=Rotation.from_matrix(plan.pad[selected,:3,:3])
        corrected_R=Rotation.from_matrix(intended[:,:3,:3])
        plan.pad[selected,:3,:3]=(source_R*Rotation.from_rotvec(w[:,None]*(source_R.inv()*corrected_R).as_rotvec())).as_matrix()
        plan.pad[selected,:3,3]+=w[:,None]*(intended[:,:3,3]-plan.pad[selected,:3,3])
        (r/"measured_seat_anchor.json").write_text(json.dumps(dict(source_frames=frames[samples].tolist(),
             physical_support_began=int(frames[contact]), before_requested_open=f, anchor=anchor.tolist()),indent=2)+"\n")
    return plan

controller.contact_plan=measured_seat
controller.main()
