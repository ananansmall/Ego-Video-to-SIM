import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT = ROOT / 'examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()
def read_json(p): return json.loads(Path(p).read_text())
def parse(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (TypeError,ValueError): return None

combined=[]
summaries={}
for name in ('A','B'):
    d=OUT/name
    trace_path=d/'physics/exec_trace.npz'
    with np.load(trace_path,allow_pickle=False) as z:
        frames=z['source_frames'].astype(int)
        target=z['target_pad']; actual=z['actual_pad']
        p_err=np.linalg.norm(actual[:,:3,3]-target[:,:3,3],axis=1)*1000
        r_err=np.degrees(Rotation.from_matrix(np.einsum('nij,njk->nik',np.transpose(target[:,:3,:3],(0,2,1)),actual[:,:3,:3])).magnitude())
        base=z['base_se2']; base_target=z['base_se2_target']
        b_err=np.linalg.norm(base[:,:2]-base_target[:,:2],axis=1)*1000
        y_err=np.degrees(np.abs((base[:,2]-base_target[:,2]+np.pi)%(2*np.pi)-np.pi))
        eef={int(f):(float(p),float(r),float(bp),float(by)) for f,p,r,bp,by in zip(frames,p_err,r_err,b_err,y_err)}
        trace_sha=sha(trace_path)
        target_sha={k:hashlib.sha256(z[k].tobytes()).hexdigest() for k in ('target_pad','target_object','target_gripper_object')}
    with open(d/'clearance/clearance_frames.csv',newline='') as f:
        clear={int(row['source_frame']):row for row in csv.DictReader(f)}
    for fr in sorted(clear):
        row=clear[fr]
        p,r,bp,by=eef[fr]
        body=[parse(row.get(f'body_vs_{s}_mm')) for s in ('table','chair','desk')]
        obj=[parse(row.get(f'object_vs_{s}_mm')) for s in ('table','chair','desk')]
        body=[x for x in body if x is not None]
        obj=[x for x in obj if x is not None]
        combined.append({
            'variant':name,'source_frame':fr,
            'pad_position_error_mm':p,'pad_orientation_error_deg':r,
            'plan_ik_position_error_mm':None,'plan_ik_orientation_error_deg':None,
            'base_xy_tracking_error_mm':bp,'base_yaw_tracking_error_deg':by,
            'body_min_clearance_mm':min(body) if body else '',
            'object_min_clearance_mm':min(obj) if obj else '',
            'object_vs_robot_clearance_mm':parse(row.get('object_vs_robot_mm')),
            'grip_slip_mm':parse(row.get('grip_slip_mm')),
            'contact_pairs':row.get('contact_pairs','')
        })
    plan=d/'plan/ik_plan.npz'
    with np.load(plan,allow_pickle=False) as z:
        ik_frames=z['source_frames'].astype(int)
        pe=z['position_error_mm']; oe=z['orientation_error_deg']
    ik={int(fr):(float(p),float(o)) for fr,p,o in zip(ik_frames,pe,oe)}
    for row in combined:
        if row['variant']==name:
            row['plan_ik_position_error_mm'],row['plan_ik_orientation_error_deg']=ik[row['source_frame']]
    verdict=read_json(d/'physics/verdict.json')
    clearance=read_json(d/'clearance/clearance_summary.json')
    collision_frames=list(map(int,clearance['real_collision_frames']))
    frame_values=[r for r in combined if r['variant']==name]
    def segment(first,last):
        rs=[r for r in frame_values if first<=r['source_frame']<=last]
        coll=[f for f in collision_frames if first<=f<=last]
        slips=[r['grip_slip_mm'] for r in rs if r['grip_slip_mm'] is not None]
        return {
            'frames':[first,last], 'n_frames':len(rs), 'robot_furniture_collision_frames':coll,
            'collision_free':not coll,
            'pad_position_p95_mm':float(np.quantile([r['pad_position_error_mm'] for r in rs],.95)),
            'pad_orientation_p95_deg':float(np.quantile([r['pad_orientation_error_deg'] for r in rs],.95)),
            'grip_slip_max_mm':max(slips) if slips else None,
            'grip_slip_peak_frame':next((r['source_frame'] for r in rs if r['grip_slip_mm']==max(slips)),None) if slips else None,
        }
    summaries[name]={
        'package_pair_sha256':sha(d/'package/paired_targets.npz'),
        'trace_sha256':trace_sha,
        'target_arrays_sha256':target_sha,
        'plan_ik_p95_position_mm':float(np.quantile(pe,.95)),
        'plan_ik_p95_orientation_deg':float(np.quantile(oe,.95)),
        'executed_pad_p95_position_mm_full':verdict['executed_pad_position_p95_mm'],
        'executed_pad_p95_position_mm_carry_43_155':segment(43,155)['pad_position_p95_mm'],
        'executed_pad_p95_orientation_deg_carry_43_155':segment(43,155)['pad_orientation_p95_deg'],
        'torso_peak_deg':verdict['max_torso_pitch_deg'],
        'torso_limits_deg':verdict['torso_limit_deg'],
        'full_replay_robot_furniture_contact_frames':verdict['robot_furniture_contact_frames'],
        'full_replay_verdict':verdict['training_data_pass'],
        'collision_frames_36_168':collision_frames,
        'body_min_clearance':clearance['body_min_clearance_mm']['table'],
        'object_min_clearance':clearance['object_min_clearance_mm'],
        'max_grip_slip_pre_release_43_155':segment(43,155)['grip_slip_max_mm'],
        'max_grip_slip_release_boundary_156_168':segment(156,168)['grip_slip_max_mm'],
        'segments':{
            'approach_to_preimpact_36_123':segment(36,123),
            'contact_window_124_155':segment(124,155),
            'scheduled_release_window_156_168':segment(156,168),
        }
    }

fields=list(combined[0])
with open(OUT/'per_frame_metrics.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(combined)
(OUT/'result.json').write_text(json.dumps({'A':summaries['A'],'B':summaries['B']},indent=2)+'\n')

report='''# Pixel-UMI EAR-inspired R1 spatial A/B

## Scope

This is a local, narrow geometry experiment inspired by Environment-Aware Retargeting (EAR), not a Pixel-UMI implementation or reproduction. The official Pixel-UMI page says "Open Sourced Soon"; at check time the official paper/project page linked no implementation, checkpoint, or dataset. Project page: https://pixel-robot.com/pixel-umi/. Related Pixel system paper: https://arxiv.org/abs/2611.03648. The public paper (https://arxiv.org/abs/2611.03647) describes an offline whole-body solver using static reconstructed geometry, per-link collision spheres, head/gripper pose tracking, posture/base/joint-limit terms, and soft collision repulsion. This A/B exercises only a small transferable idea: reselect the base corridor with a larger static-scene clearance margin while holding the robot, package targets, grasp/object relation, and controller fixed.

## Frozen input and method

- Cached sample: Chairbottle exit-route C, source frames 0-591, 250 Hz physics clock, existing R1 WBC/PhysX runner. Both fresh replays executed 592 frames / 4,933 physics substeps (19.732 s).
- A: copied route C package and its 20 mm base-collision-hull A* corridor.
- B: same A* and same collision hull, but 40 mm furniture-mesh buffer. Preflight showed 60 mm and above put the fixed start/goal station inside the inflated corridor; 40 mm is the maximum feasible fixed-station margin in this search.
- A/B paired packages differ only in `base_reference_se2`. `T_world_pad`, `T_world_object`, `T_pad_object`, gripper commands, grip states, and source-frame mapping are exactly equal. Scene mesh hashes and all runner/controller settings are shared.
- The route constraint is 2D against furniture footprints intersecting the base collision z-band. Validation uses actual PhysX collision geometry at 250 Hz plus per-source-frame 3D distance checks for every robot link and the carried object. The latter is a discrete frame audit; substep contacts provide the continuous-in-time collision signal within each physics step.

## Results

| Metric | A: 20 mm | B: 40 mm |
|---|---:|---:|
| Offline IK pad position p95 | 33.55 mm | 39.11 mm |
| Offline IK orientation p95 | 9.55 deg | 12.03 deg |
| Executed pad position p95, F43-155 | {a_pad:.2f} mm | {b_pad:.2f} mm |
| Executed pad orientation p95, F43-155 | {a_ori:.2f}? | {b_ori:.2f}? |
| First furniture collision, F36-168 | F128 | F124 |
| Collision frames, F36-168 | {a_col} | {b_col} |
| Minimum body clearance to table, F36-168 | {a_clear:.3f} mm at F{a_clear_frame} ({a_link}) | {b_clear:.3f} mm at F{b_clear_frame} ({b_link}) |
| Maximum case/body slip, F43-155 | {a_slip:.2f} mm at F{a_slip_frame} | {b_slip:.2f} mm at F{b_slip_frame} |
| Slip at scheduled release boundary, F156-168 | {a_release_slip:.2f} mm | {b_release_slip:.2f} mm at F156 |
| Peak middle torso pitch / limit | {a_torso:.2f}? / 45 deg | {b_torso:.2f}? / 45 deg |
| Full replay verdict | fail | fail |

B reduced the audited furniture-contact frame count from 40 to 12, but shifted the first collision four frames earlier (F128 to F124) and did not create meaningful clearance: both minima remain below 0.1 mm. Both runs pass F36-123, then fail the whole-body geometry gate in F124-155; B contacts at F124/F126, while A starts at F128. Both also have contacts in the scheduled release window F156-168, and neither reached an authorized supported release. The 29.63 mm B slip at F156 is reported at the release boundary; B's pre-release maximum through F155 is {b_slip:.2f} mm, so it is not counted as carry slip.

Both runs exceed the middle torso's 45 deg limit (A {a_torso:.2f}?, B {b_torso:.2f}?); B also worsens offline IK p95 by 5.56 mm and 2.49 deg. B reduces full-episode executed-pad p95 from {a_full:.1f} to {b_full:.1f} mm, but that does not rescue the collision/tilt failure. This indicates that increasing a base-only map buffer does not produce EAR's full-body posture adaptation on this sample; the present local route reference and standard R1 IK/controller fail to turn the static margin into dynamic clearance.

## Interpretation boundary

The experiment reused the repository's metric scene meshes and target trajectories; it did not reconstruct static geometry from synchronized human depth, separate moving objects with occupancy/free-space evidence, implement geometric fabrics or per-link repulsive posture optimization, or perform Pixel's calibrated per-joint delay learning. The separate delay probe is maintained by the parent task. This run includes no policy learning, REAM camera masking, DAgger interventions, Pixel hardware, sensor collection, or claim about Pixel-UMI task scores. The result is a measured negative portability test of one EAR-like clearance-margin idea on the R1 cache.

## Artifacts

- `manifest.json`: source pair and scene mesh hashes, exact frozen-array contract, A/B route definition.
- `A/` and `B/`: independent input packages, IK plans, physics traces/logs, and full clearance audits.
- `per_frame_metrics.csv`: joined F36-168 3D link/object clearance, contact pairs, pad position/orientation error, base tracking error, planned IK error, and grip slip for both variants.
- `result.json`: segment-level numeric summary.
- `COMMANDS.md`: exact replay and audit commands.
'''
vals={
'a_pad':summaries['A']['executed_pad_p95_position_mm_carry_43_155'],
'b_pad':summaries['B']['executed_pad_p95_position_mm_carry_43_155'],
'a_ori':summaries['A']['executed_pad_p95_orientation_deg_carry_43_155'],
'b_ori':summaries['B']['executed_pad_p95_orientation_deg_carry_43_155'],
'a_col':len([f for f in summaries['A']['collision_frames_36_168'] if 36<=f<=168]),
'b_col':len([f for f in summaries['B']['collision_frames_36_168'] if 36<=f<=168]),
'a_clear':summaries['A']['body_min_clearance']['value'],
'a_clear_frame':summaries['A']['body_min_clearance']['source_frame'],
'a_link':summaries['A']['body_min_clearance']['link'],
'b_clear':summaries['B']['body_min_clearance']['value'],
'b_clear_frame':summaries['B']['body_min_clearance']['source_frame'],
'b_link':summaries['B']['body_min_clearance']['link'],
'a_slip':summaries['A']['max_grip_slip_pre_release_43_155'],
'b_slip':summaries['B']['max_grip_slip_pre_release_43_155'],
'a_slip_frame':summaries['A']['segments']['contact_window_124_155']['grip_slip_peak_frame'],
'b_slip_frame':summaries['B']['segments']['contact_window_124_155']['grip_slip_peak_frame'],
'a_release_slip':summaries['A']['max_grip_slip_release_boundary_156_168'],
'b_release_slip':summaries['B']['max_grip_slip_release_boundary_156_168'],
'a_torso':summaries['A']['torso_peak_deg'][1],
'b_torso':summaries['B']['torso_peak_deg'][1],
'a_full':summaries['A']['executed_pad_p95_position_mm_full'],
'b_full':summaries['B']['executed_pad_p95_position_mm_full'],
}
report=report.replace('{a_release_slip:.2f}', 'not measured').replace('{b_release_slip:.2f}', f"{vals['b_release_slip']:.2f}")
(OUT/'REPORT.md').write_text(report.format(**vals))
print(json.dumps({'summary':summaries,'report':str(OUT/'REPORT.md'),'csv':str(OUT/'per_frame_metrics.csv')},indent=2))
