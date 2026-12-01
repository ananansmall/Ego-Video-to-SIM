import json,hashlib,sys
from pathlib import Path
ROOT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
sys.path.insert(0,str(ROOT/"examples/456483158-mobile-grasp/scene_agile"))
import replay_paired_scene as rp
out=ROOT/"examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/mobile-plan-paircorr3"
pkg=out/"package";plan=out/"ik/ik_plan.npz";metrics=out/"ik/ik_metrics.json"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
a={"approved":True,"package_sha256":rp.package_sha256(pkg),"ik_plan_sha256":sha(plan),"ik_metrics_sha256":sha(metrics)}
(out/"reach_approval.json").write_text(json.dumps(a,indent=2)+"\n")
print(json.dumps(a,indent=2))




