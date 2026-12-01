from pathlib import Path
import json
import numpy as np
p=Path("examples/456483158-mobile-grasp/runs/support-transfer-20261117/gate_regression")
positive=p/"456_positive"; old=Path("examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/baseline/frozen/refined_replay")
off=p/"offset_source/physics"; empty=p/"missing_support/physics"; nonoverlap=p/"456_disjoint_contacts"
def read(d): return json.loads((d/"verdict.json").read_text())
a=np.load(positive/"exec_trace.npz")
b=np.load(off/"exec_trace.npz")
o=np.load(old/"exec_trace.npz")
note=dict(canonical_456=read(positive),shifted_456=read(off),displaced_chair=read(empty),
          disjoint_grip_and_load=read(nonoverlap),unloaded_ep4_sandbox=read(p/"ep4_existing_bench_negative"))
start=note["canonical_456"]["release_authorized_source_frame"]
note["before_open_exact_to_historical"]={k:bool(np.array_equal(a[k][:start],o[k][:start])) for k in (
    "actual_pad","actual_object","q_actual","finger_joint_targets","physics_substeps","bilateral","contact_impulses")}
note["shifted_label_delta"]=int(b["source_frames"][0]-a["source_frames"][0])
note["shifted_actual_trace_exact"]={k:bool(np.array_equal(a[k],b[k])) for k in (
    "actual_pad","actual_object","q_actual","physics_substeps","bilateral","chair_held_load_impulse","contact_impulses","finger_joint_targets","command_frames")}
note["original_contact_gates_stable"]=bool(note["canonical_456"]["training_data_pass"] and note["shifted_456"]["training_data_pass"])
note["displaced_chair_holds_closed"]=note["displaced_chair"]["release_authorized_source_frame"] is None
note["disjoint_grip_and_load_holds_closed"]=note["disjoint_grip_and_load"]["release_authorized_source_frame"] is None
assert all(note["before_open_exact_to_historical"].values()),note["before_open_exact_to_historical"]
assert all(note["shifted_actual_trace_exact"].values())
assert note["original_contact_gates_stable"] and note["displaced_chair_holds_closed"] and note["disjoint_grip_and_load_holds_closed"]
(p/"checks.json").write_text(json.dumps(note,indent=2)+"\n")
print(json.dumps({k:v for k,v in note.items() if k in ("before_open_exact_to_historical","shifted_actual_trace_exact","shifted_label_delta","displaced_chair_holds_closed","disjoint_grip_and_load_holds_closed")},indent=2))

