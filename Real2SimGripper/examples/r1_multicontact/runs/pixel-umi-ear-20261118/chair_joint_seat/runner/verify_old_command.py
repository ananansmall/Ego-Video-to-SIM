import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT=ROOT/'examples/r1_multicontact/runs/pixel-umi-ear-20261118/chair_joint_seat'
sys.path.insert(0,str(ROOT/'examples/456483158-mobile-grasp/scene_agile'))
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(OUT/'runner'))
from cb_large_range_sim import _build_scene,bp,rg
from seat_ik import JointSeatSafety

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('trace',type=Path)
    ap.add_argument('--out',type=Path,default=OUT/'preflight/old_command_clearance.csv')
    args=ap.parse_args()
    meta=json.loads((OUT/'package/geometry.json').read_text())
    with np.load(OUT/'package/paired_targets.npz',allow_pickle=False) as z:
        supports=z['src_frames']
    with np.load(args.trace,allow_pickle=False) as z:
        tr={k:z[k] for k in z.files}
    scene,robot=_build_scene(planar_base=True)
    joints=robot.get_active_joints();ji={j.get_name():i for i,j in enumerate(joints)}
    planar=[ji[n] for n in ('planar_joint_x','planar_joint_y','planar_joint_yaw')]
    arm=[ji[f'right_arm_joint{i}'] for i in range(1,7)]+[ji[f'torso_joint{i}'] for i in range(1,5)]
    fingers=[ji[f'right_gripper_finger_joint{i}'] for i in (1,2)]
    arm_cols=np.asarray(tr['arm_joint_indices'],int)
    finger_cols=np.asarray(tr['finger_joint_indices'],int)
    initial_xy=np.asarray(rg.R1_BASE_P)[:2]
    initial_yaw=Rotation.from_quat(np.asarray(rg.R1_BASE_Q)[[1,2,3,0]]).as_euler('xyz')[2]
    offset=np.r_[initial_xy,initial_yaw]
    lim=np.vstack((bp._limits('right'),[joints[i].get_limits()[0] for i in arm[6:]]))
    pitch=np.radians(np.asarray(meta.get('torso_pitch_limit_deg',[35,45,18]))-
                     np.asarray(meta.get('torso_pitch_tracking_margin_deg',[0,0,0])))
    check=JointSeatSafety(robot,arm,fingers,planar,offset,lim,pitch,OUT/'package',meta['supports'])
    rows=[]
    for i in range(1,len(tr['source_frames'])):
        result=check.sweep_self(tr['base_se2'][i-1],tr['q_actual'][i-1,arm_cols],
            tr['q_actual'][i-1,finger_cols],tr['base_se2_target'][i],
            tr['arm_joint_targets'][i],tr['finger_joint_targets'][i],samples=7)
        rows.append({'source_frame':int(tr['source_frames'][i]),
                     'issued_command_source_frame':int(tr['source_frames'][tr['command_frames'][i]]),
                     'swept_min_self_mm':result['min_self_m']*1000,
                     'rejected':bool(result['min_self_m']<check.self_margin)})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    row=next(x for x in rows if x['source_frame']==161)
    if not row['rejected']:
        raise SystemExit(f'known bad F161 command not rejected: {row}')
    print(json.dumps({'known_bad_source_frame':161,'result':row,'rows':len(rows),
                      'checker_margin_mm':check.self_margin*1000},indent=2))

if __name__=='__main__':
    main()
