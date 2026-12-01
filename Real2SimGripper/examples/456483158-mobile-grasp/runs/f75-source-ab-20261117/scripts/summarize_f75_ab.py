#!/usr/bin/env python3
import csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
RUN = ROOT / "examples/456483158-mobile-grasp/runs/f75-source-ab-20261117"
EVIDENCE = ROOT / "examples/456483158-mobile-grasp/runs/f75-source-evidence-20261117"
STAGE0 = RUN / "stage0/stage0_trace.npz"

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def pos_err(a, b):
    return np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1) * 1000.0

def rot_err(a, b):
    return np.degrees(Rotation.from_matrix(a[:, :3, :3].transpose(0, 2, 1) @ b[:, :3, :3]).magnitude())

manifest = json.loads((RUN / "stage0/manifest.json").read_text())
with np.load(STAGE0) as z:
    frames = z["src_frames"].copy()
    s0_pad = z["T_world_pad"].copy()
    s0_obj = z["T_world_object"].copy()
    obj_unavail = z["object_unavailable"].astype(bool)
    obj_observed = z["object_observed"].astype(bool)
    obj_filled = z["object_filled"].astype(bool)
base_pair = RUN / "baseline/frozen/refined/paired_targets.npz"
with np.load(base_pair) as z:
    old_obj = z["T_world_object"].copy()
    old_raw = z["T_world_pad_retarget"].copy()
    old_pad = z["T_world_pad"].copy()
f75_obj_delta = float(np.linalg.norm(s0_obj[75, :3, 3] - old_obj[75, :3, 3]) * 1000.0)
f75_obj_angle = float(rot_err(s0_obj[75:76], old_obj[75:76])[0])

with open(RUN / "event_window_trace.csv", "w", newline="") as f:
    fields = [
        "candidate", "source_frame", "command_frame", "contact_blend",
        "pad_target_vs_raw_mm", "pad_target_vs_raw_deg", "actual_pad_vs_target_mm",
        "actual_pad_vs_target_deg", "grip_target_left_mm", "grip_target_right_mm",
        "raw_grip_left_mm", "raw_grip_right_mm", "bilateral_substeps",
        "left_finger_impulse_ns", "right_finger_impulse_ns", "table_impulse_ns",
        "chair_impulse_ns", "ground_impulse_ns", "actual_object_x_m", "actual_object_y_m",
        "actual_object_z_m", "target_object_x_m", "target_object_y_m", "target_object_z_m",
        "actual_object_vs_frozen_target_mm", "actual_object_vs_stage0_object_mm",
        "stage0_object_available", "case_bottom_z_m"
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for cand in ("A_old_local", "B_source_local"):
        folder = RUN / "candidates" / cand
        with np.load(folder / "refined/paired_targets.npz") as p:
            pt = p["T_world_pad"].copy()
            raw = p["T_world_pad_retarget"].copy()
            grip = p["grip"].copy()
            raw_grip = p["grip_retarget"].copy()
            alpha = p["contact_blend"].copy()
        with np.load(folder / "refined_replay/exec_trace.npz") as t:
            actual_pad = t["actual_pad"].copy()
            target_pad = t["target_pad"].copy()
            actual_obj = t["actual_object"].copy()
            target_obj = t["target_object"].copy()
            bilateral = t["bilateral"].copy()
            command = t["command_frames"].copy()
        with open(folder / "refined_replay/physics_frames.csv") as p:
            physics = list(csv.DictReader(p))
        err_actual_pad = pos_err(actual_pad, target_pad)
        ang_actual_pad = rot_err(actual_pad, target_pad)
        err_target_raw = pos_err(pt, raw)
        ang_target_raw = rot_err(pt, raw)
        err_obj_target = pos_err(actual_obj, target_obj)
        err_obj_stage0 = pos_err(actual_obj, s0_obj)
        for i in range(60, 141):
            row = physics[i]
            writer.writerow({
                "candidate": cand, "source_frame": int(frames[i]), "command_frame": int(command[i]),
                "contact_blend": float(alpha[i]), "pad_target_vs_raw_mm": float(err_target_raw[i]),
                "pad_target_vs_raw_deg": float(ang_target_raw[i]),
                "actual_pad_vs_target_mm": float(err_actual_pad[i]),
                "actual_pad_vs_target_deg": float(ang_actual_pad[i]),
                "grip_target_left_mm": float(grip[i, 0] * 1000),
                "grip_target_right_mm": float(grip[i, 1] * 1000),
                "raw_grip_left_mm": float(raw_grip[i, 0] * 1000),
                "raw_grip_right_mm": float(raw_grip[i, 1] * 1000),
                "bilateral_substeps": int(bilateral[i]),
                "left_finger_impulse_ns": float(row["right_gripper_finger_link1_impulse_ns"]),
                "right_finger_impulse_ns": float(row["right_gripper_finger_link2_impulse_ns"]),
                "table_impulse_ns": float(row["table_impulse_ns"]),
                "chair_impulse_ns": float(row["chair_impulse_ns"]),
                "ground_impulse_ns": float(row["ground_impulse_ns"]),
                "actual_object_x_m": float(actual_obj[i, 0, 3]),
                "actual_object_y_m": float(actual_obj[i, 1, 3]),
                "actual_object_z_m": float(actual_obj[i, 2, 3]),
                "target_object_x_m": float(target_obj[i, 0, 3]),
                "target_object_y_m": float(target_obj[i, 1, 3]),
                "target_object_z_m": float(target_obj[i, 2, 3]),
                "actual_object_vs_frozen_target_mm": float(err_obj_target[i]),
                "actual_object_vs_stage0_object_mm": "" if obj_unavail[i] else float(err_obj_stage0[i]),
                "stage0_object_available": not bool(obj_unavail[i]),
                "case_bottom_z_m": float(row["case_bottom_z_m"])
            })

summary = {
    "scope": "Full 300-frame strict-window A/B with unchanged frozen dynamic box/model; physical contacts are model evidence, not source truth.",
    "source": {
        "video_sha256": manifest["source_video_sha256"],
        "visual_evidence_directory": str(EVIDENCE),
        "contact": "F64-F66 visible narrow gap; F68-F69 plausible touch with top corner occluded; F70 first unambiguous pinch.",
        "lift": "F74-F78 underside/support remains occluded; F82 first visually confirmed carried state; F90 separated table shadow.",
        "physical_box_reference": "Frozen original calibrated T_world_object target in both candidate packages; same free dynamic actor and assets."
    },
    "references": {
        "stage0_hand": "Original retarget hand pad/grip from frozen package; 300 observed hand frames.",
        "stage0_object": "Independent paired_refined object track: 20 observed anchors, 266 filled/interpolated rows, F286-F299 unavailable.",
        "stage0_raw_object_vs_frozen_physical_target_at_F75": {
            "translation_mm": f75_obj_delta,
            "rotation_deg": f75_obj_angle,
            "interpretation": "Reference-definition conflict; not used to assert contact or lift.",
        },
        "broad_old_pair_vs_raw_hand_p95_mm": 289.4083643951953,
        "broad_old_pair_vs_raw_hand_max_mm": 320.2012764130309,
        "broad_pair_max_frame": 75,
        "raw_vs_old_pair_translation_mm_F90_F91": pos_err(old_raw[90:92], old_pad[90:92]).tolist()
    },
    "frozen_benchmark": {
        "trace_sha256": sha(RUN / "baseline/frozen/refined_replay/exec_trace.npz"),
        "training_data_pass": json.loads((RUN / "baseline/frozen/refined_replay/verdict.json").read_text())["training_data_pass"],
        "trace_audit": json.loads((RUN / "baseline/frozen/audit").read_text())["runs"][0],
        "trajectory_metrics": json.loads((RUN / "baseline/frozen/report/metrics.json").read_text())["deviation_chain"],
        "carry": "F80-F241, max slip 4.902 mm, measured open F245 after authorization F245, 1.836 s independent support."
    },
    "candidates": {}
}

for cand in ("A_old_local", "B_source_local"):
    folder = RUN / "candidates" / cand
    assertions = json.loads((folder / "array_assertions.json").read_text())
    plan = json.loads((folder / "refined_ik/ik_metrics.json").read_text())
    verdict = json.loads((folder / "refined_replay/verdict.json").read_text())
    audit = json.loads((folder / "trace_audit.json").read_text())["runs"][0]
    metrics = json.loads((folder / "report/metrics.json").read_text())
    report_summary = {}
    for name in ("optimized_pair_vs_original_retarget", "ik_fk_vs_optimized_pair",
                 "physics_vs_command_axis", "physics_vs_stage0_same_source",
                 "physics_vs_optimized_pair", "object_physics_vs_command",
                 "object_physics_vs_stage0"):
        m = metrics[name]
        report_summary[name] = {
            "valid_frames": m["valid_frames"],
            "median_mm": m["median"],
            "p95_mm": m["p95"],
            "max_mm": m["max"]
        }
    media = {}
    for name in ("four_views.mp4", "robot_fpv.mp4", "source_and_sim.mp4"):
        path = folder / "refined_replay" / name
        media[name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    summary["candidates"][cand] = {
        "array_assertions": assertions,
        "ik": {k: plan[k] for k in ("position_p95_mm", "orientation_p95_deg",
                                    "joint_limit_violation_frames", "frames_within_5deg_of_joint_limit",
                                    "max_base_step_mm", "max_base_yaw_step_deg", "max_joint_step_deg")},
        "physics_verdict": {k: verdict[k] for k in (
            "physics_substeps", "physical_time_s", "executed_pad_position_p95_mm",
            "bilateral_contact_frames", "first_bilateral_source_frame",
            "first_lift_with_bilateral_source_frame", "lift_with_bilateral_frames",
            "bilateral_carry_while_moving_frames", "first_chair_contact_source_frame",
            "ground_contact_frames", "robot_furniture_contact_frames",
            "final_actual_bottom_above_chair_mm", "training_data_pass",
            "measured_open_source_frame", "release_authorized_source_frame")},
        "trace_audit": {
            "audit_status": audit["audit_status"],
            "events": [{k: v for k, v in e.items() if k in (
                "source_events", "carry_frames", "carry_contact_loss_frames",
                "carry_slip_mm_max", "carry_turn_deg_max", "all_audited_checks_pass")}
                for e in audit["events"]]
        },
        "trajectory_metrics": report_summary,
        "media": media
    }

(RUN / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
