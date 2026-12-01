import csv,json,hashlib,cv2
from pathlib import Path
import numpy as np,sys
root=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/mobile-plan-paircorr3")
r=root/"replay";v=json.loads((r/"verdict.json").read_text());t=np.load(r/"exec_trace.npz");frames=t["source_frames"]
sys.path.insert(0,"/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile")
import replay_paired_scene as rp
q=t["q_actual"];arm=t["arm_joint_indices"];pitch=np.degrees(rp.lrt.torso_link_pitch(q[:,arm[6:9]]))
def tilt(T):
 z=T[:3,2];return float(np.degrees(np.arccos(np.clip(z[2]/np.linalg.norm(z),-1,1))))
lookup={int(f):i for i,f in enumerate(frames)}
rows=list(csv.DictReader((r/"physics_frames.csv").open()))
byf={int(x["source_frame"]):x for x in rows}
selected=[]
for f in [222,223,224,225,226,227,228,229,255,271,281,282,430,480,545,555,567,569,570,571,572,573,574,575,576,577,580,588,591]:
 i=lookup[f];x=byf[f]
 selected.append({"frame":f,"object_center_m":t["actual_object"][i,:3,3].tolist(),"object_tilt_deg":tilt(t["actual_object"][i]),"bilateral_substeps":int(x["bilateral_substeps"]),"chair_only_substeps":int(x["chair_only_substeps"]),"chair_impulse_Ns":float(x["chair_impulse_ns"]),"left_finger_impulse_Ns":float(x["right_gripper_finger_link1_impulse_ns"]),"right_finger_impulse_Ns":float(x["right_gripper_finger_link2_impulse_ns"]),"other_impulse_Ns":float(x["other_impulse_ns"])})
def probe(p):
 cap=cv2.VideoCapture(str(p))
 out={"nb_frames":int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),"fps":float(cap.get(cv2.CAP_PROP_FPS))}
 cap.release()
 return out

videos={}
for name in ["four_views.mp4","robot_fpv.mp4","source_and_sim.mp4"]:
 p=r/name;videos[name]={"bytes":p.stat().st_size,**probe(p),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
report={"verdict":v,"torso_peak_abs_deg":np.max(np.abs(pitch),axis=0).tolist(),"torso_peak_frames":[int(frames[i]) for i in np.argmax(np.abs(pitch),axis=0)],"selected_frames":selected,"videos":videos,"ras_final_glb_sha256":v["ras_final_glb_sha256"],"target_npz_sha256":hashlib.sha256((root/"package/paired_targets.npz").read_bytes()).hexdigest()}
(root/"final_audit.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({"verdict":v,"torso_peak_abs_deg":report["torso_peak_abs_deg"],"torso_peak_frames":report["torso_peak_frames"],"selected_frames":selected,"videos":videos,"target_npz_sha256":report["target_npz_sha256"]},indent=2))




