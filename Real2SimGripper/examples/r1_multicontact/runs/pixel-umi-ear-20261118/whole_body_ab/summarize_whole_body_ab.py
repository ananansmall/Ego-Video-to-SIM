import csv, json, math
from pathlib import Path
ROOT = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab')
def read_csv(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def num(x):
    try: return float(x) if x not in ('', None) else None
    except (ValueError, TypeError): return None
def link(n): return '_link' in n
def phase(k):
    if k <= 31: return 'approach'
    if k <= 41: return 'first_capture'
    if k <= 155: return 'first_carry_window'
    if k <= 228: return 'table_support_and_regrasp'
    if k <= 569: return 'second_carry_window'
    return 'white_chair_placement_window'
allplans=read_csv(ROOT/'B/plan/planned_clearance.csv')
planmetrics=json.loads((ROOT/'B/plan/plan_metrics.json').read_text())
plans={v:{} for v in ('A','B')}
for r in allplans: plans[r['variant']][int(r['source_frame'])]=r
combined=[]; summary={}
for v in ('A','B'):
    d=ROOT/v; frames=read_csv(d/'physics/physics_frames.csv'); audit=read_csv(d/'clearance_full/clearance_frames.csv')
    assert len(frames)==592 and len(audit)==592 and [int(r['source_frame']) for r in frames]==list(range(592))
    aud={int(r['source_frame']):r for r in audit}; contacts=json.loads((d/'physics/robot_contact_audit.json').read_text())
    pair_by_frame={int(x['source_frame']):x['pairs'] for x in contacts}; env_frames=set(); self_frames=set(); env_pairs={}; self_pairs={}; other_frames=set()
    for fr,pairs in pair_by_frame.items():
        for a,b in pairs:
            if link(a) and link(b):
                self_frames.add(fr); key=' ↔ '.join(sorted((a,b))); self_pairs[key]=self_pairs.get(key,0)+1
            elif link(a) != link(b):
                env_frames.add(fr); key=' ↔ '.join(sorted((a,b))); env_pairs[key]=env_pairs.get(key,0)+1
            else: other_frames.add(fr)
    for k in range(592):
        fr=frames[k]; au=aud[k]; pl=plans[v][k]; pairs=pair_by_frame.get(k,[])
        env=[sorted((a,b)) for a,b in pairs if link(a)!=link(b)]; selfp=[sorted((a,b)) for a,b in pairs if link(a) and link(b)]
        row={'variant':v,'source_frame':k,'phase':phase(k)}; row.update(fr)
        row.update({f'audit_{key}':value for key,value in au.items() if key!='source_frame'})
        row.update({f'planned_{key}':value for key,value in pl.items() if key not in ('source_frame','variant')})
        row['physx_environment_pairs']=json.dumps(env,separators=(',',':')); row['physx_self_collision_pairs']=json.dumps(selfp,separators=(',',':'))
        row['physx_environment_collision']=int(bool(env)); row['physx_self_collision']=int(bool(selfp)); combined.append(row)
    vjson=json.loads((d/'physics/verdict.json').read_text()); cjson=json.loads((d/'clearance_full/clearance_summary.json').read_text())
    byframe={int(r['source_frame']):r for r in frames}; initial=[byframe[i] for i in range(32,56)]; carry=[byframe[i] for i in range(42,156)]
    bf=vjson['first_bilateral_source_frame']; lf=vjson['first_lift_with_bilateral_source_frame']; bottom0=num(byframe[41]['case_bottom_z_m'])
    stage_bottom={str(k):num(byframe[k]['case_bottom_z_m']) for k in (0,32,35,41,42,43,44,55,155,156,228,229,570,591)}
    p95=sorted(num(r['pad_error_mm']) for r in initial)[math.ceil(.95*len(initial))-1]
    summary[v]={
      'source_range':[0,591],'frames':592,'trace_sha256':vjson['trace_sha256'],'package_sha256':vjson['package_sha256'],'physical_time_s':vjson['physical_time_s'],'physics_substeps':vjson['physics_substeps'],
      'first_bilateral_source_frame':bf,'first_lift_source_frame':lf,'first_bilateral_substeps':int(byframe[bf]['bilateral_substeps']),'first_bilateral_pad_error_mm':num(byframe[bf]['pad_error_mm']),
      'first_bilateral_finger_impulses_ns':[num(byframe[bf]['right_gripper_finger_link1_impulse_ns']),num(byframe[bf]['right_gripper_finger_link2_impulse_ns'])],
      'initial_capture_F32_55_max_pad_error_mm':max(num(r['pad_error_mm']) for r in initial),'initial_capture_F32_55_p95_pad_error_mm':p95,
      'first_lift_pad_error_mm':num(byframe[lf]['pad_error_mm']) if lf is not None else None,
      'first_carry_F42_155_lift_frames':sum(int(r['lift_with_bilateral'])>0 for r in carry),'first_carry_F42_155_bilateral_frames':sum(int(r['bilateral_substeps'])>0 for r in carry),
      'first_carry_F42_155_bottom_displacement_from_F41_mm':(num(byframe[155]['case_bottom_z_m'])-bottom0)*1000,'case_bottom_z_m_selected_frames':stage_bottom,
      'executed_pad_position_p95_mm':vjson['executed_pad_position_p95_mm'],'planned_pad_position_p95_mm':planmetrics['A_same_geometry_metrics' if v=='A' else 'B_joint_wbc_metrics']['pad_position_p95_mm'],
      'planned_pad_orientation_p95_deg':planmetrics['A_same_geometry_metrics' if v=='A' else 'B_joint_wbc_metrics']['pad_orientation_p95_deg'],'torso_limit_deg':vjson['torso_limit_deg'],'torso_peak_deg':vjson['max_torso_pitch_deg'],
      'scene_collision_frames_count':len(env_frames),'scene_collision_frames':[min(env_frames),max(env_frames)] if env_frames else [],'scene_contact_pair_frame_counts':env_pairs,
      'self_collision_frames_count':len(self_frames),'self_collision_frames':[min(self_frames),max(self_frames)] if self_frames else [],'self_contact_pair_frame_counts':self_pairs,'other_contact_frames':sorted(other_frames),
      'F0_55_environment_collision_frames':sorted(k for k in env_frames if k<=55),'F0_55_self_collision_frames':sorted(k for k in self_frames if k<=55),
      'object_robot_clearance_min_mm':cjson['object_min_clearance_mm']['robot']['value'],'object_robot_clearance_min_source_frame':cjson['object_min_clearance_mm']['robot']['source_frame'],
      'object_support_min_clearance_mm':cjson['object_min_clearance_mm']['supports'],'body_support_min_clearance_mm':cjson['body_min_clearance_mm'],
      'max_grip_slip_mm':cjson['grip_slip_mm']['max'],'max_grip_slip_source_frame':cjson['grip_slip_mm']['source_frame'],
      'final_bottom_above_chair_mm':vjson['final_actual_bottom_above_chair_mm'],'chair_contact_before_release':vjson['chair_contact_before_release'],'final_chair_only_seconds':vjson['continuous_chair_only_after_release_s'],
      'base_travel_m':vjson['base_travel_m'],'base_within_50mm_of_release_position_before_release_frames':vjson['base_within_50mm_of_release_position_before_release_frames'],
      'replay_pass':False,'clearance_audit_pass':cjson['pass'],'clearance_checks':cjson['checks']}
assert len(combined)==1184 and summary['A']['trace_sha256']!=summary['B']['trace_sha256']
fields=[]
for r in combined:
    for k in r:
        if k not in fields: fields.append(k)
with (ROOT/'per_frame_results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(combined)
def clean(x):
    if isinstance(x,float) and not math.isfinite(x): return None
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list): return [clean(v) for v in x]
    return x
(ROOT/'result.json').write_text(json.dumps(clean(summary),indent=2,allow_nan=False)+'\n')
manifest=json.loads((ROOT/'manifest.json').read_text())
manifest['B']='Full-frame joint whole-body IK re-solves base x/y/yaw plus arm/torso/joints, with collision residuals against static scene geometry and modeled held-case geometry during source-timed carry windows.'
manifest['B_only_plan_q_changes']=False; manifest['base_locked_to_A_plan']=False
manifest['base_reference_constraint']='B keeps the frozen package base_reference_se2 as reference; base x/y/yaw are optimized within +/-20 mm and +/-5 degrees with per-frame step limits.'
manifest['physical_hold_caveat']='The modeled second carry window F229-F569 comes from reviewed source timing; A has no verified regrasp in its physical trace, and B did not lift the object. Do not interpret B as a physically held-object success.'
(ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
def f(x,n=2): return 'n/a' if x is None else f'{x:.{n}f}'
rA,rB=summary['A'],summary['B']; plan=json.loads((ROOT/'B/plan/plan_metrics.json').read_text())
report=f'''# Whole-body EAR-style clearance A/B (Chairbottle)

## Result

Both variants failed the full F0-F591 task. Environment-aware B improved worst planned sphere clearances and reduced actual robot-scene contacts, but degraded first capture: A made bilateral contact at F32 and lifted by F42; B had only 3 bilateral substeps at F35 and never lifted. Both runs had 433 self-collision frames beginning F159. Neither completed supported chair placement.

| Measure | A: current-code route C | B: joint whole-body clearance solve |
|---|---:|---:|
| Planned pad position P95 / orientation P95 | {f(rA['planned_pad_position_p95_mm'])} mm / {f(rA['planned_pad_orientation_p95_deg'])}° | {f(rB['planned_pad_position_p95_mm'])} mm / {f(rB['planned_pad_orientation_p95_deg'])}° |
| Planned min robot sphere clearance | {f(plan['A_same_geometry_metrics']['min_robot_clearance_mm'])} mm | {f(plan['B_joint_wbc_metrics']['min_robot_clearance_mm'])} mm |
| Planned min upper body clearance | {f(plan['A_same_geometry_metrics']['min_upper_clearance_mm'])} mm | {f(plan['B_joint_wbc_metrics']['min_upper_clearance_mm'])} mm |
| Planned min held-case clearance | {f(plan['A_same_geometry_metrics']['min_held_object_clearance_mm'])} mm | {f(plan['B_joint_wbc_metrics']['min_held_object_clearance_mm'])} mm |
| Actual robot-scene contact frames | {rA['scene_collision_frames_count']} (F{rA['scene_collision_frames'][0]}-F{rA['scene_collision_frames'][-1]}) | {rB['scene_collision_frames_count']} (F{rB['scene_collision_frames'][0]}-F{rB['scene_collision_frames'][-1]}) |
| Actual self-collision frames | {rA['self_collision_frames_count']} (F{rA['self_collision_frames'][0]}-F{rA['self_collision_frames'][-1]}) | {rB['self_collision_frames_count']} (F{rB['self_collision_frames'][0]}-F{rB['self_collision_frames'][-1]}) |
| First bilateral contact | F{rA['first_bilateral_source_frame']}: {rA['first_bilateral_substeps']} substeps, {f(rA['first_bilateral_pad_error_mm'])} mm pad error | F{rB['first_bilateral_source_frame']}: {rB['first_bilateral_substeps']} substeps, {f(rB['first_bilateral_pad_error_mm'])} mm pad error |
| Lift with bilateral contact F42-F155 | {rA['first_carry_F42_155_lift_frames']}/114 frames; bottom rose {f(rA['first_carry_F42_155_bottom_displacement_from_F41_mm'])} mm through F155 | {rB['first_carry_F42_155_lift_frames']}/114 frames; bottom displacement {f(rB['first_carry_F42_155_bottom_displacement_from_F41_mm'])} mm |
| Executed pad position P95 | {f(rA['executed_pad_position_p95_mm'])} mm | {f(rB['executed_pad_position_p95_mm'])} mm |
| Torso pitch peak (limits 35°/45°/18°) | {', '.join(f(x) for x in rA['torso_peak_deg'])}° | {', '.join(f(x) for x in rB['torso_peak_deg'])}° |
| Max measured grip slip | {f(rA['max_grip_slip_mm'])} mm at F{rA['max_grip_slip_source_frame']} | {f(rB['max_grip_slip_mm'])} mm at F{rB['max_grip_slip_source_frame']} (no lift; not evidence of a hold) |
| Final case bottom relative to white chair | {f(rA['final_bottom_above_chair_mm'])} mm | {f(rB['final_bottom_above_chair_mm'])} mm |

## Initial capture and collision breakdown

- A first bilateral contact is F32: 7 bilateral substeps, finger impulses {f(rA['first_bilateral_finger_impulses_ns'][0],3)} / {f(rA['first_bilateral_finger_impulses_ns'][1],3)} N·s, pad error {f(rA['first_bilateral_pad_error_mm'])} mm. F42 is the first lifted frame (pad error {f(rA['first_lift_pad_error_mm'])} mm); lift-with-bilateral is reported in 114/114 frames through F155. Case bottom rises {f(rA['first_carry_F42_155_bottom_displacement_from_F41_mm'])} mm by F155. First robot-scene collision is later, at F128. The trace has no successful second regrasp and later placement fails.
- B first bilateral contact is F35: 3 substeps, finger impulses {f(rB['first_bilateral_finger_impulses_ns'][0],3)} / {f(rB['first_bilateral_finger_impulses_ns'][1],3)} N·s, pad error {f(rB['first_bilateral_pad_error_mm'])} mm; no lift occurs in F42-F155. Neither run has a scene or self collision in F0-F55.
- PhysX pairs are split into robot-environment contacts (one robot link and one non-robot actor) and self-collisions (two robot links). A's scene contacts begin F128; B has four scene-contact frames F159-F162. Both have self-collision F159-F591 (433 frames), mainly right_arm_link6–torso_link1 ({rA['self_contact_pair_frame_counts'].get('right_arm_link6 ↔ torso_link1',0)} A / {rB['self_contact_pair_frame_counts'].get('right_arm_link6 ↔ torso_link1',0)} B frames) and right_gripper_link–torso_link1 ({rA['self_contact_pair_frame_counts'].get('right_gripper_link ↔ torso_link1',0)} A / {rB['self_contact_pair_frame_counts'].get('right_gripper_link ↔ torso_link1',0)} B). The B plan included robot–environment and modeled held-case–environment residuals, but no self-collision residual.
- B scene contacts are steer_motor_link1–table at F159-F161 and table–wheel_motor_link1 at F162. Reduced scene contact does not mean collision-free motion; the long self-collision episode remains.

## Method and limits

A is the fresh current-code route-C full replay retained from spatial_ab/A. B uses the same frozen package, frames, target pad/object transforms, grip commands, controller, clock, and original base_reference_se2 as reference. B re-solves base x/y/yaw plus arm/torso/joints within ±20 mm and ±5° of the reference; per-frame caps are 25 mm base step, 5° yaw step, and 10° joint step. It uses 34 bounding spheres from available robot collision shapes and four PCA-bin spheres for the case against 12,000 static mesh surface points per scene mesh, with 20 mm margin and weight 42. This is a kinematic sphere approximation; audit uses original PhysX collision shapes.

The case residual is active in modeled carry windows F42-F155 and F229-F569, inactive in the expected table and white-chair support windows. A's physical trace confirms only the first carry and has no verified regrasp; B never lifts the case. The second modeled window is source-timing assumption, not measured hold. Full-frame audits cover 592 frames per variant with 10 mm slip limit. Neither plan nor replay includes self-collision avoidance. This is an EAR-style adaptation on cached R1 data, not Pixel-UMI implementation, training, or a learned result.

## Artifacts

- B/plan/planned_clearance.csv: per-frame planned A/B clearance and pad errors.
- per_frame_results.csv: 1,184 rows (A/B × 592) with planned metrics, PhysX scene/self pairs, actual clearances, slip, and phase labels.
- A/physics/exec_trace.npz and B/physics/exec_trace.npz: full simulation traces.
- A/clearance_full/clearance_frames.csv and B/clearance_full/clearance_frames.csv: original-shape per-frame audits.
- result.json: machine-readable result and trace hashes.
- COMMANDS.md: exact B plan/replay and A/B audit commands; A provenance points to the retained fresh spatial_ab/A run.
'''
(ROOT/'REPORT.md').write_text(report)
commands='''# Reproduction commands

Remote working directory: /cto_studio/linzhengan/3d_ws/Real2SimGripper. Runtime: /tmp/embodiedgen-local/bin/python; environment: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.

    cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

    # B: full F0-F591 joint base + arm/torso collision-aware plan
    /tmp/embodiedgen-local/bin/python examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/ear_joint_plan.py --first 0 --last 591 --out examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/B/plan --margin-mm 20 --weight 42 --max-nfev 45

    # B: full PhysX replay using frozen B package and generated plan
    /tmp/embodiedgen-local/bin/python examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/B/package examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/B/physics --plan examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/B/plan/ik_plan.npz

    # Full-frame original-PhysX clearance audit: A
    /tmp/embodiedgen-local/bin/python scripts/clearance_audit.py --trace examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/A/physics/exec_trace.npz --package examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/A/package --out examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/A/clearance_full --frames 0 591 --slip-limit-mm 10

    # Full-frame original-PhysX clearance audit: B
    /tmp/embodiedgen-local/bin/python scripts/clearance_audit.py --trace examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/B/physics/exec_trace.npz --package examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/B/package --out examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/B/clearance_full --frames 0 591 --slip-limit-mm 10

A is the previously retained fresh current-code F0-F591 route-C run in spatial_ab/A, copied into this isolated folder for same-frame audit. Its original invocation line was not retained; trace SHA-256 is recorded in result.json and manifest.json. B replay and both audit commands above completed.
'''
(ROOT/'COMMANDS.md').write_text(commands)
print(json.dumps({v:{k:summary[v][k] for k in ('first_bilateral_source_frame','first_bilateral_substeps','first_bilateral_pad_error_mm','first_lift_source_frame','first_carry_F42_155_lift_frames','scene_collision_frames_count','self_collision_frames_count','F0_55_environment_collision_frames','F0_55_self_collision_frames')} for v in ('A','B')},indent=2))
print('wrote report, commands, 1184-row per-frame file, result JSON, and corrected manifest')
