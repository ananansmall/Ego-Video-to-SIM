#!/usr/bin/env python3
"""Build compact per-phase summary digest from 456/chairbottle drop.json + construction.json."""
import json, sys
from pathlib import Path


def phase_summary(d):
    pos, neg = d["positive"], d["negative"]
    return {
        "source_frame": d["source_frame"],
        "pair_support": d["pair_support"],
        "positive": {
            "settled": pos["settled"], "settle_step": pos["settle_step"],
            "rest_true_bottom_z": round(pos["rest_true_bottom_z"], 4),
            "rest_up_tilt_deg": round(pos["rest_up_tilt_deg"], 3),
            "tail_40ms_drift_mm": pos["tail_40ms_drift_mm"],
            "first_contact": pos["first_contact"],
            "support_vertical_impulse": round(pos["support_vertical_impulse_sum"], 4),
            "ground_impulse": round(pos["ground_impulse_sum"], 4),
            "supported_on_support": pos["supported_on_support"],
        },
        "negative": {
            "settled": neg["settled"],
            "rest_true_bottom_z": round(neg["rest_true_bottom_z"], 4),
            "first_contact_other": neg["first_contact"]["other"] if neg["first_contact"] else None,
            "ground_impulse": round(neg["ground_impulse_sum"], 4),
            "supported_on_support": neg["supported_on_support"],
        },
    }


def main():
    for p in sys.argv[1:]:
        d = json.load(open(p))
        print(f"== {Path(p).name} (object {d['object']}) ==")
        for name, ph in d["phases"].items():
            print(json.dumps({name: phase_summary(ph)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
