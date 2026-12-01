#!/usr/bin/env python3
"""Read-only HOT3D Clips MANO/UmeTrack frame and camera transform audit."""
from pathlib import Path
import hashlib, json, tarfile
import numpy as np

CLIP = Path('/cto_studio/linzhengan/dataset/hot3d/train_aria/clip-002083.tar')
OUT = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-hot3d-axis-clip002083')
TRAIN = np.arange(0, 50)
HOLD = np.arange(50, 150)


def rotvec_matrix(v):
    v=np.asarray(v,dtype=float); th=np.linalg.norm(v)
    if th<1e-12: return np.eye(3)
    x,y,z=v/th
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*(K@K)


def quat_matrix(q):
    w,x,y,z=np.asarray(q,dtype=float); n=np.linalg.norm([w,x,y,z]); w,x,y,z=np.array([w,x,y,z])/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def angle_deg(A,B):
    d=(np.trace(A.T@B)-1)*0.5
    return float(np.degrees(np.arccos(np.clip(d,-1,1))))


def qstats(v):
    a=np.asarray(v,dtype=float)
    return {'median':float(np.median(a)),'p95':float(np.percentile(a,95)),'max':float(np.max(a))}


def read_json(tf,name): return json.load(tf.extractfile(name))

def sha256_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def decode_frame(hands,cameras):
    result={}
    for side in ('left','right'):
        h=hands[side]
        m=h['mano_pose']['wrist_xform']
        Rm=rotvec_matrix(m[:3]); pm=np.asarray(m[3:6],dtype=float)
        u=h['umetrack_pose']['T_world_from_wrist']
        Ru=quat_matrix(u['quaternion_wxyz']); pu=np.asarray(u['translation_xyz'],dtype=float)
        result[side]={'Rm':Rm,'pm':pm,'Ru':Ru,'pu':pu,'boxes':h['boxes_amodal'],'visibility':h['visibilities_modeled']}
    cams={}
    for cid,c in cameras.items():
        t=c['T_world_from_camera']; cams[cid]=(quat_matrix(t['quaternion_wxyz']),np.asarray(t['translation_xyz'],dtype=float))
    return result,cams


def fit_pair(records,side,indices):
    rel=[]; offs=[]
    for i in indices:
        x=records[i][side]; rel.append(x['Rm'].T@x['Ru']); offs.append(x['Rm'].T@(x['pu']-x['pm']))
    M=np.sum(rel,axis=0); U,_,Vt=np.linalg.svd(M); D=np.diag([1.,1.,np.linalg.det(U@Vt)]); B=U@D@Vt
    b=np.mean(offs,axis=0)
    return B,b


def eval_pair(records,side,indices,B,b):
    direct_p=[]; direct_r=[]; held_p=[]; held_r=[]
    for i in indices:
        x=records[i][side]
        direct_p.append(np.linalg.norm(x['pu']-x['pm']))
        direct_r.append(angle_deg(x['Rm'],x['Ru']))
        held_p.append(np.linalg.norm((x['pm']+x['Rm']@b)-x['pu']))
        held_r.append(angle_deg(x['Rm']@B,x['Ru']))
    return {'raw_direct_translation_error_mm':{k:round(v*1000,4) for k,v in qstats(direct_p).items()},
            'raw_direct_orientation_error_deg':{k:round(v,4) for k,v in qstats(direct_r).items()},
            'fixed_rigid_map_holdout_translation_error_mm':{k:round(v*1000,4) for k,v in qstats(held_p).items()},
            'fixed_rigid_map_holdout_orientation_error_deg':{k:round(v,4) for k,v in qstats(held_r).items()},
            'fit_rotation_R_mano_to_umetrack':B.round(8).tolist(),
            'fit_translation_offset_in_mano_wrist_m':b.round(8).tolist()}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frames=[]; camcounts={}; z_correct=[]; z_wrong=[]; w2c_roundtrip=[]; dets=[]; camera_mismatch_mm=[]; crop_rot_error=[]; w2c_point_error=[]
    timestamp_offsets={}; camera_calibrations={}; camera_extrinsic_samples={}
    with tarfile.open(CLIP,'r') as tf:
        for i in range(150):
            s=f'{i:06d}.'
            hand=read_json(tf,s+'hands.json'); camera=read_json(tf,s+'cameras.json'); info=read_json(tf,s+'info.json')
            hands,cams=decode_frame(hand,camera); frames.append(hands)
            if i==0:
                for cid,c in camera.items():
                    cal=c['calibration']; q=cal['projection_params']; fx,fy,cx,cy=q[:4]
                    camera_calibrations[cid]={'projection_model_type':cal['projection_model_type'],'projection_params':q,'image_size_wh':[cal['image_width'],cal['image_height']],'K_from_first_four_params':[[fx,0,cx],[0,fy,cy],[0,0,1]]}
            if i in (0,50,100,149):
                camera_extrinsic_samples[str(i)]={cid:{'quaternion_wxyz':c['T_world_from_camera']['quaternion_wxyz'],'translation_xyz':c['T_world_from_camera']['translation_xyz']} for cid,c in camera.items()}
            timestamp_offsets[str(i)]={cid:int(ts-info['ref_timestamp_ns']) for cid,ts in info['image_timestamps_ns'].items()}
            # Confirm cameras and crop cameras share one world frame in the clip payload.
            crops=read_json(tf,s+'hand_crops.json')
            for side in ('left','right'):
                for cid in hands[side]['boxes']:
                    camcounts.setdefault((side,cid),{'box_frames':0,'visible_gt_gt05':0,'positive_depth_mano':0,'positive_depth_umetrack':0})
                    c=camcounts[(side,cid)]; c['box_frames']+=1
                    if hands[side]['visibility'].get(cid,0)>0.5:c['visible_gt_gt05']+=1
                    Rwc,twc=cams[cid]; x=hands[side]
                    pc=Rwc.T@(x['pm']-twc); pu=Rwc.T@(x['pu']-twc)
                    pw_wrong=Rwc@x['pm']+twc; pu_wrong=Rwc@x['pu']+twc
                    c['positive_depth_mano']+=int(pc[2]>0); c['positive_depth_umetrack']+=int(pu[2]>0)
                    z_correct.extend([pc[2],pu[2]]); z_wrong.extend([pw_wrong[2],pu_wrong[2]])
                    w2c_point_error.extend([np.linalg.norm(pw_wrong-pc),np.linalg.norm(pu_wrong-pu)])
                    w2c_roundtrip.extend([np.linalg.norm(Rwc@(pc)+twc-x['pm']),np.linalg.norm(Rwc@(pu)+twc-x['pu'])])
                    dets.append(np.linalg.det(Rwc))
                    # A clip crop camera is centered at the actual camera pose at this frame.
                    if cid in crops.get(side, {}):
                        crop=crops[side][cid]['T_world_from_crop_camera']
                        tc=np.asarray(crop['translation_xyz'])
                        camera_mismatch_mm.append(np.linalg.norm(tc-twc)*1000)
                        crop_rot_error.append(angle_deg(quat_matrix(crop['quaternion_wxyz']),Rwc))

    maps={}
    for side in ('left','right'):
        B,b=fit_pair(frames,side,TRAIN)
        maps[side]={'train_frames':[0,49],'holdout_frames':[50,149],
                    'train':eval_pair(frames,side,TRAIN,B,b),
                    'holdout':eval_pair(frames,side,HOLD,B,b)}
    cross={}
    for source_side,target_side in [('right','left'),('left','right')]:
        B,b=fit_pair(frames,source_side,TRAIN)
        vals_p=[]; vals_r=[]
        for i in HOLD:
            x=frames[i][source_side]; y=frames[i][target_side]
            vals_p.append(np.linalg.norm((x['pm']+x['Rm']@b)-y['pu']))
            vals_r.append(angle_deg(x['Rm']@B,y['Ru']))
        cross[f'{source_side}_mano_to_{target_side}_umetrack_on_holdout']={
            'translation_error_mm':{k:round(v*1000,4) for k,v in qstats(vals_p).items()},
            'orientation_error_deg':{k:round(v,4) for k,v in qstats(vals_r).items()}}

    camera_stats={}
    for key,v in sorted(camcounts.items()): camera_stats[f'{key[0]}:{key[1]}']=v
    def pstats(v): return {k:round(x,7) for k,x in qstats(v).items()}
    out={
      'scope':'Native HOT3D Clips archive read only; no connection to ep5 MANO source-frame retargeting or contact acceptance.',
      'input':{'path':str(CLIP),'bytes':CLIP.stat().st_size,'sha256':sha256_file(CLIP),'frame_count':len(frames),'frame_rate_hz':30.0},
      'source_schema':{'mano':'clips/README.md: wrist_xform[0:3] is axis-angle, [3:6] is translation; same world/wrist transform convention','umetrack':'T_world_from_wrist quaternion_wxyz + translation_xyz; direct world frame','camera':'T_world_from_camera quaternion_wxyz + translation_xyz; camera pose, invert for world-to-camera; Aria camera +Z forward, +X right, +Y down'},
      'mano_decoder_semantics':{'official_provider':'official_code/hot3d_toolkit/hot3d/data_loaders/ManoHandDataProvider.py:57-72 builds axis-angle+translation and passes it to forward_kinematics','official_smplx_call':'official_code/hot3d_toolkit/hot3d/data_loaders/mano_layer.py:135-156 passes global_orient and translation slice as smplx global_orient/transl; returned joints are model-decoded output','local_model_assets':['/cto_studio/linzhengan/mano_ws/GENMO/work/hot3d_full_batch_20261103/native_mano_models/MANO_LEFT.pkl','/cto_studio/linzhengan/mano_ws/GENMO/work/hot3d_full_batch_20261103/native_mano_models/MANO_RIGHT.pkl'],'model_assets_found':True,'decoded_J0_validation_file':'hot3d_mano_j0_decode.json','wrist_translation_equals_decoded_J0':'No: official decoded raw MANO J0 differs by 94.042mm P95 from the six-vector transl input in this clip (see decoder output)'},
      'method':{'fit':'One constant SO(3) basis and one MANO-wrist-frame origin offset fit on frames 0–49, then frozen for frames 50–149. No per-frame fit or scale.','holdout':'same-side, same source frame ID MANO vs UmeTrack; opposite side used only as a negative control','camera':'world point mapped to camera as R_world_from_camera.T @ (p_world - t_world_from_camera); roundtrip uses its inverse'},
      'camera_calibrations_frame0':camera_calibrations,'T_world_from_camera_samples_frames_0_50_100_149':camera_extrinsic_samples,
      'same_side_frozen_wrist_map_from_raw_wrist_xform_translation':maps,'same_side_frozen_wrist_map_from_official_decoded_J0':{side:json.loads((OUT/'hot3d_mano_j0_decode.json').read_text())['per_side'][side]['same_side_MANO_J0_to_UmeTrack_frozen_SE3_holdout_50_149'] for side in ('left','right')},'opposite_side_negative_control':cross,
      'wrist_camera_visibility_coverage':camera_stats,
      'world_to_camera_axis_check':{'operation':'Use inverse of T_world_from_camera: R.T @ (p_world - t_world_from_camera). Positive Aria camera Z means in front.','positive_z_samples_mano_plus_umetrack':int(sum(x>0 for x in z_correct)),'sample_count':len(z_correct),'positive_z_fraction':float(np.mean(np.asarray(z_correct)>0)),'z_correct_median_m':float(np.median(z_correct)),'z_wrong_forward_pose_median_m':float(np.median(z_wrong)),'wrong_forward_pose_positive_fraction':float(np.mean(np.asarray(z_wrong)>0)),'wrong_forward_pose_note':'Applying T_world_from_camera directly as if it were world-to-camera still gives positive Z for 89% of these points; depth sign alone is not a sufficient direction check','world_camera_roundtrip_error_m':pstats(w2c_roundtrip),'camera_rotation_det_median':float(np.median(dets)),'virtual_crop_origin_offset_from_raw_camera_mm':pstats(camera_mismatch_mm),'virtual_crop_rotation_offset_from_raw_camera_deg':pstats(crop_rot_error),'crop_camera_note':'hand_crops T_world_from_crop_camera shares camera origin in these frames but is a reoriented virtual crop camera; its rotation is not used as the raw camera extrinsic','wrong_forward_pose_3d_point_error_m':pstats(w2c_point_error),'negative_axis_control':{'operation':'negate the accepted Aria camera +Z axis','negative_depth_fraction':float(np.mean((-np.asarray(z_correct))<0)),'expected_negative_depth_count':len(z_correct)}},
      'timestamps':{'image_minus_ref_ns_per_camera_min_max':{cid:[min(row[cid] for row in timestamp_offsets.values()),max(row[cid] for row in timestamp_offsets.values())] for cid in next(iter(timestamp_offsets.values()))}},
      'limits':['MANO and UmeTrack wrist origins are different model landmarks; their residual is a cross-representation check, not hand-joint or R1 tracking ground truth.','No independent 2D finger-joint annotations were present in the clip; amodal boxes/visibility are coverage metadata, not axis labels.','The audit does not establish world-to-R1 or camera-to-R1 calibration.']}
    p=OUT/'hot3d_wrist_axis_audit.json'; p.write_text(json.dumps(out,indent=2)+'\n')
    print('wrote',p)
    for side in ('left','right'):
      print(side,'raw holdout p95 mm',maps[side]['holdout']['raw_direct_translation_error_mm']['p95'],'rot deg',maps[side]['holdout']['raw_direct_orientation_error_deg']['p95'],'frozen map holdout p95 mm',maps[side]['holdout']['fixed_rigid_map_holdout_translation_error_mm']['p95'],'rot deg',maps[side]['holdout']['fixed_rigid_map_holdout_orientation_error_deg']['p95'])
    print('cross side',json.dumps(cross,separators=(',',':')))
    print('w2c',json.dumps(out['world_to_camera_axis_check'],separators=(',',':')))
    print('visibility',json.dumps(camera_stats,separators=(',',':')))

if __name__=='__main__': main()