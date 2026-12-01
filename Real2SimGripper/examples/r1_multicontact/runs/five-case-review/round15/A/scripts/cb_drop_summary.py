#!/usr/bin/env python3
"""Build the A-section drop summary JSON: clearance, first contact, normal,
vertical support, final tilt & drift for 456 and chairbottle phases."""
import json, sys
from pathlib import Path

OUT = Path(sys.argv[1])
ab = {
    "456": "/tmp/456-drop-final/drop.json",
    "chairbottle": "/tmp/cb-drop-final/drop.json",
}


def summarize(d):
    """d = drop.json parsed. Returns list of phase summaries with required fields."""
    rows = []
    for name, ph in d["phases"].items():
        p, n = ph["positive"], ph["negative"]
        # drop start: object bottom vs support top
        # support top inferred from rest: object true bottom at rest == support top (unless tilted)
        fc = p["first_contact"]
        rows.append({
            "phase": name, "source_frame": ph["source_frame"],
            "pair_support": ph["pair_support"],
            "drop_start_true_bottom_z_m": p["start_true_bottom_z"],
            "drop_start_up_tilt_deg": p["start_up_tilt_deg"],
            "rest_true_bottom_z_m": p["rest_true_bottom_z"],
            "rest_up_tilt_deg": p["rest_up_tilt_deg"],
            "tail_40ms_drift_mm": p["tail_40ms_drift_mm"],
            "settled": p["settled"], "settle_step": p["settle_step"],
            "first_contact_frame": fc["frame"], "first_contact_other": fc["other"],
            "first_contact_body_bottom_z_m": fc["body_bottom_z"],
            "contact_normal": p["contacts"][0]["normal"] if p["contacts"] else None,
            "support_vertical_impulse": p["support_vertical_impulse_sum"],
            "ground_impulse": p["ground_impulse_sum"],
            "supported_on_support": p["supported_on_support"],
            "negative_rest_true_bottom_z_m": n["rest_true_bottom_z"],
            "negative_first_contact_other": n["first_contact"]["other"] if n["first_contact"] else None,
            "negative_ground_impulse": n["ground_impulse_sum"],
            "negative_supported_on_support": n["supported_on_support"],
        })
    return rows


payload = {"schema": "a_section_drop_summary_v1"}
for sample, path in ab.items():
    d = json.load(open(path))
    payload[sample] = {
        "object": d["object"], "pair": d["pair"], "drop_mm_m": d["drop_mm_m"],
        "phases": summarize(d),
    }
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "drop_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2))
