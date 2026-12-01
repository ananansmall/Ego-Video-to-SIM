import csv
import hashlib
import json
from pathlib import Path
import numpy as np
root = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
out = root / "examples/chairbottle/chair-full-luna-20261116"
stage = root / "examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5"
agile = Path("/cto_studio/linzhengan/mano_ws/AGILE/output/chairbottle_v2/agile_right_targets_592.npz")
d = np.load(agile, allow_pickle=False)
states = d["grip_states"]
changes = np.r_[0, np.flatnonzero(states[1:] != states[:-1]) + 1]
ranges = [{"state": int(states[i]), "first": int(i),
           "last": int((changes[j+1]-1) if j+1 < len(changes) else len(states)-1)}
          for j, i in enumerate(changes)]
event_frames = [0, 12, 24, 30, 36, 42, 80, 120, 150, 156, 162, 168, 176,
                184, 192, 204, 216, 222, 228, 240, 360, 480, 498, 499, 500,
                509, 510, 570, 576, 588, 591]
source = {
    "agile_path": str(agile),
    "agile_sha256": hashlib.sha256(agile.read_bytes()).hexdigest(),
    "agile_keys": d.files,
    "agile_frame_count": len(states),
    "agile_valid_frame_count": int(d["valid"].sum()),
    "agile_state_names": d["grip_state_names"].tolist(),
    "agile_state_ranges": ranges,
    "agile_event_samples": [
        {"frame": f, "state": int(states[f]), "grip": d["grip"][f].tolist(),
         "valid": bool(d["valid"][f])} for f in event_frames],
}
windows_path = stage / "ef3r-contact-audit/reviewed_source_windows.json"
source["reviewed_windows"] = json.loads(windows_path.read_text())
candidates = stage / "ef3r-contact-audit/source_contact_candidates.csv"
with candidates.open(newline="") as f:
    rows = list(csv.DictReader(f))
source["ef3r_csv_fields"] = list(rows[0]) if rows else []
frame_key = next((k for k in (rows[0].keys() if rows else []) if "frame" in k.lower()), None)
source["ef3r_event_rows"] = [
    r for r in rows if frame_key and r.get(frame_key, "").isdigit()
    and int(r[frame_key]) in {12, 24, 30, 36, 42, 156, 162, 168, 192, 204,
                              216, 222, 228, 498, 499, 500, 509, 510, 570, 576, 588}
]
audit = json.loads((stage / "ef3r-contact-audit/source_contact_audit.json").read_text())
source["ef3r_audit_summary"] = audit
source["ras_dynamic_summary"] = json.loads((root / "examples/chairbottle/ras-r1.rdYfGP/ras/dynamic_pointclouds/trajectory_info.json").read_text())
source["ras_pick_place"] = json.loads((root / "examples/chairbottle/ras-r1.rdYfGP/ras/pick_place_frames.json").read_text())
(out / "source_diagnosis.json").write_text(json.dumps(source, indent=2) + "\n")
print(json.dumps({
    "agile_sha256": source["agile_sha256"],
    "agile_keys": source["agile_keys"],
    "agile_frame_count": source["agile_frame_count"],
    "agile_valid_frame_count": source["agile_valid_frame_count"],
    "agile_state_names": source["agile_state_names"],
    "agile_state_ranges": source["agile_state_ranges"],
    "agile_event_samples": source["agile_event_samples"],
    "ef3r_csv_fields": source["ef3r_csv_fields"],
    "ef3r_event_rows": source["ef3r_event_rows"],
    "ef3r_audit_keys": list(audit) if isinstance(audit, dict) else type(audit).__name__,
    "ef3r_audit_summary": {k:v for k,v in audit.items() if not isinstance(v, (dict, list))} if isinstance(audit, dict) else None,
    "ras_pick_place": source["ras_pick_place"]
}, indent=2))