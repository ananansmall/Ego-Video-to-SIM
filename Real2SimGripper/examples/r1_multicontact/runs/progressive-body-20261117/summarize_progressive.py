import json
from pathlib import Path
r=Path(__file__).resolve().parent
cases={
  "headset_baseline":r/"headset-baseline",
  "headset_global":r/"headset-fixed",
  "headset_protected":r/"headset-protected",
  "chairbottle_baseline":r/"chair-baseline",
  "chairbottle_global":r/"chairbottle",
  "chairbottle_protected":r/"chairbottle-protected"
}
results={}
for label,folder in cases.items():
 p=folder/"contact_replay_audit.json"
 if not p.is_file():
  continue
 a=json.loads(p.read_text())
 v=a["verdict"]
 results[label]={
  "base":a["base"],"torso":a["torso"],"right_wrist":a["wrist"]["right"],
  "stances":a["station_checks"],"placements":a["placements"],
  "release":v["release_event_source_frames"],"optimized_rows":v.get("optimized_motion_rows"),
  "collision_rows":v["robot_support_collision_frames"],"ground_rows":v["object_ground_contact_frames"]
 }
(r/"ab_summary.json").write_text(json.dumps(results,indent=2)+"\n")
for key,v in results.items():
 b=v["base"]; t=v["torso"]; w=v["right_wrist"]
 target=w["actual_vs_pair_p95_mm_deg"]
 print(key, "rows",v["optimized_rows"],"base path/net",round(b["path_m"],3),round(b["net_travel_m"],3),"xy/yaw acceleration",
        round(b["xy_accel_p95_m_s2"],3),round(b["yaw_accel_p95_deg_s2"],2),
        "torso accel",*[round(x,2) for x in t["pitch_acceleration_abs_p95_deg_s2"]],
        "right error",*[round(x,2) for x in target], "collisions",v["collision_rows"])
 for q in v["placements"]:
  print(" placement",q["independent_seconds"],q.get("final_tilt_deg"),q.get("final_xy_to_pair_mm"),q.get("maximum_xy_motion_mm"))
