"""Export the verified upright seating targets as ordinary shared replay input."""
from pathlib import Path
import sys
import numpy as np

r=Path(__file__).resolve().parent
sys.path.insert(0,str(r.parents[3]))
from contact_replay_policy import contact_plan

p=np.load(r/"package/paired_targets.npz")
probe=np.load(r/"replay-refined-depth/contact_probe/multicontact_trace.npz")
accepted=np.load(r/"replay-refined-depth/multicontact_trace.npz")
frames=p["src_frames"]
assert np.array_equal(frames,probe["source_frames"]) and np.array_equal(frames,accepted["source_frames"])
support=probe["support_impulse_by_name"].sum(0)+(probe["ground_contact_substeps"]>0)
plan=contact_plan(frames,p["T_world_pad"],p["T_world_object"],p["grip"].max(1),np.ones(len(frames),bool),
                  probe["actual_pad"],probe["actual_object"],probe["bilateral_substeps"],support,probe["physics_substeps"])
refined=accepted["commanded_pad"]
mask=plan.holder & np.any(refined != plan.pad,axis=(1,2))
assert np.count_nonzero(mask)>0 and np.all(accepted["bilateral_substeps"][mask]>0)
np.savez_compressed(r/"package-verified-seat/placement_refinement.npz",src_frames=frames,T_world_pad=refined,valid=mask)
print(f"Exported {int(mask.sum())} measured-refinement rows aligned with the verified grasp")
