import json,hashlib
from pathlib import Path
root=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
base=root/"examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch"
p=base/"mobile_leg_manifest_paircorr3.json"
m=json.loads(p.read_text())
m["targets_npz"]=str(base/"wood_white_contact_anchored_376f_paircorr3.npz")
m["targets_sha256"]=hashlib.sha256(Path(m["targets_npz"]).read_bytes()).hexdigest()
m["target_jaw_gap_max_mm"]=3.463793995431138
m["torso_pitch_limit_deg"]=[35.,45.,18.]
m["torso_pitch_tracking_margin_deg"]=[0.,0.,0.]
m["base_reference_xy_tolerance_m"]=0.02
m["base_reference_yaw_tolerance_deg"]=5.
c=json.loads((base/"independent_native_fk_candidates.json").read_text())["candidates"]
w=next(x for x in c if x["candidate_id"]=="wood_base_1")
qd=dict(zip(w["joint_names"],w["qpos"]))
m["ik_initial_arm_seed_rad"]=[qd[f"right_arm_joint{i}"] for i in range(1,7)]+[qd[f"torso_joint{i}"] for i in range(1,5)]
m["wood_endpoint_candidate_id"]="wood_base_1"
m["white_endpoint_candidate_id"]="white_wide_1"
p.write_text(json.dumps(m,indent=2)+"\n")
print(json.dumps({k:m[k] for k in ("targets_npz","targets_sha256","target_jaw_gap_max_mm","torso_pitch_limit_deg","torso_pitch_tracking_margin_deg","base_reference_xy_tolerance_m","base_reference_yaw_tolerance_deg","ik_initial_arm_seed_rad")},indent=2))





