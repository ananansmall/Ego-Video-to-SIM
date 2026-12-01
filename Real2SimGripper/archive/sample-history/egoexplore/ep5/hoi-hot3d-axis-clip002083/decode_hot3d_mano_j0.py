#!/usr/bin/env python3
"""Decode HOT3D MANO landmarks with the local official HOT3D MANO layer."""
from pathlib import Path
import hashlib,json,sys,tarfile
import numpy as np
import torch

CLIP=Path('/cto_studio/linzhengan/dataset/hot3d/train_aria/clip-002083.tar')
MODEL_DIR=Path('/cto_studio/linzhengan/mano_ws/GENMO/work/hot3d_full_batch_20261103/native_mano_models')
OFFICIAL=Path('/cto_studio/linzhengan/dataset/hot3d/official_code/hot3d_toolkit/hot3d')
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OFFICIAL))
from data_loaders.mano_layer import MANOHandModel

torch.set_num_threads(1)

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def rotvec_matrix(v):
 v=np.asarray(v,dtype=float); th=np.linalg.norm(v)
 if th<1e-12:return np.eye(3)
 x,y,z=v/th; K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
 return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*(K@K)

def quat_matrix(q):
 w,x,y,z=np.asarray(q,dtype=float); q=np.array([w,x,y,z])/np.linalg.norm([w,x,y,z]);w,x,y,z=q
 return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def angle(A,B): return float(np.degrees(np.arccos(np.clip((np.trace(A.T@B)-1)/2,-1,1))))
def stats(v):
 a=np.asarray(v,dtype=float)
 return {k:round(float(f(a)*1000),5) for k,f in [('median',np.median),('p95',lambda x:np.percentile(x,95)),('max',np.max)]}
def svd_mean_rot(Rs):
 M=np.sum(Rs,axis=0);U,_,Vt=np.linalg.svd(M);D=np.diag([1.,1.,np.linalg.det(U@Vt)]);return U@D@Vt

frames={s:[] for s in ('left','right')}; um={s:[] for s in ('left','right')}; mats={s:[] for s in ('left','right')}; inputs={s:[] for s in ('left','right')}
with tarfile.open(CLIP,'r') as tf:
 shapes=json.load(tf.extractfile('__hand_shapes.json__'))['mano']
 shape=torch.tensor(shapes,dtype=torch.float32)
 model=MANOHandModel(str(MODEL_DIR),joint_mapper=None)
 for i in range(150):
  h=json.load(tf.extractfile(f'{i:06d}.hands.json'))
  for side in ('left','right'):
   m=h[side]['mano_pose']; u=h[side]['umetrack_pose']['T_world_from_wrist']; x=np.asarray(m['wrist_xform'],dtype=np.float32)
   frames[side].append((np.asarray(m['thetas'],dtype=np.float32),x))
   um[side].append(np.asarray(u['translation_xyz'],dtype=float))
   mats[side].append(quat_matrix(u['quaternion_wxyz']))
for side,right in [('left',False),('right',True)]:
 pose=torch.tensor(np.stack([x[0] for x in frames[side]]),dtype=torch.float32)
 gx=torch.tensor(np.stack([x[1] for x in frames[side]]),dtype=torch.float32)
 isright=torch.full((150,),right,dtype=torch.bool)
 with torch.no_grad(): verts,joints=model.forward_kinematics(shape,pose,gx,isright)
 j=joints.cpu().numpy(); t=gx[:,3:].cpu().numpy(); R=np.stack([rotvec_matrix(x[1][:3]) for x in frames[side]])
 # With joint_mapper=None, native MANO output index 0 is the wrist root; appended fingertip vertices are 16=thumb, 17=index.
 p_u=np.asarray(um[side]); Ru=np.asarray(mats[side]); raw_direct=np.linalg.norm(p_u-t,axis=1)
 j0_delta=j[:,0]-t; j0_norm=np.linalg.norm(j0_delta,axis=1)
 B=svd_mean_rot(np.stack([R[i].T@Ru[i] for i in range(50)]))
 b=np.mean(np.stack([R[i].T@(p_u[i]-j[i,0]) for i in range(50)]),axis=0)
 p_err=np.array([np.linalg.norm(j[i,0]+R[i]@b-p_u[i]) for i in range(50,150)])
 r_err=np.array([angle(R[i]@B,Ru[i]) for i in range(50,150)])
 idx=[0,50,100,149]
 inputs[side]={
   'decoded_root_J0_minus_wrist_xform_translation_mm':{'median':float(np.median(j0_norm)*1000),'p95':float(np.percentile(j0_norm,95)*1000),'max':float(j0_norm.max()*1000)},
   'decoded_root_J0_minus_wrist_xform_vector_mean_mm':(j0_delta.mean(0)*1000).round(5).tolist(),
   'decoded_root_J0_offset_vector_std_mm':(j0_delta.std(axis=0)*1000).round(8).tolist(),
   'decoded_root_J0_offset_max_deviation_from_mean_mm':float(np.linalg.norm(j0_delta-j0_delta.mean(0),axis=1).max()*1000),
   'same_side_MANO_J0_to_UmeTrack_frozen_SE3_holdout_50_149':{'translation_error_mm':{'median':float(np.median(p_err)*1000),'p95':float(np.percentile(p_err,95)*1000),'max':float(p_err.max()*1000)},'orientation_error_deg':{'median':float(np.median(r_err)),'p95':float(np.percentile(r_err,95)),'max':float(r_err.max())},'fit_translation_offset_in_MANO_root_frame_m':b.round(8).tolist(),'fit_rotation_R_mano_to_umetrack':B.round(8).tolist()},
   'same_side_MANO_input_translation_to_UmeTrack_raw_holdout_p95_mm':float(np.percentile(raw_direct[50:],95)*1000),
   'sample_frames':{str(i):{'mano_wrist_xform_translation_world_m':t[i].round(8).tolist(),'decoded_J0_world_m':j[i,0].round(8).tolist(),'J0_minus_translation_mm':((j[i,0]-t[i])*1000).round(5).tolist(),'thumb_tip_world_m':j[i,16].round(8).tolist(),'index_tip_world_m':j[i,17].round(8).tolist(),'umetrack_wrist_translation_world_m':p_u[i].round(8).tolist()} for i in idx},
   'all_frame_decoded_landmarks_shape':list(j.shape),
 }

out={'scope':'Uses local native MANO model assets and official HOT3D MANOHandModel; decodes all 150 same-frame clip MANO poses for left and right. This remains a HOT3D representation check, not an ep5/R1 validation.',
 'input':{'clip':str(CLIP),'sha256':sha(CLIP),'frames':150,'fps':30.0,'mano_shape_parameter_count':len(shapes)},
 'decoder':{'environment':'/home/linzhengan/miniconda3/envs/gem_env/bin/python','class':'official_code/hot3d_toolkit/hot3d/data_loaders/mano_layer.py:MANOHandModel','models':{n:{'path':str(MODEL_DIR/n),'resolved':str((MODEL_DIR/n).resolve()),'sha256':sha((MODEL_DIR/n).resolve())} for n in ['MANO_LEFT.pkl','MANO_RIGHT.pkl']},'joint_mapper':None,'joint_order':'Official MANO raw joint output: index 0 is wrist-root J0; code appends fingertips in dict order, index 16=thumb tip, index 17=index tip. global_orient and transl are taken directly from wrist_xform.'},
 'split':{'train_frames':[0,49],'heldout_frames':[50,149],'map':'Per-side one rigid rotation/origin offset fitted on first 50 and frozen on next 100; no scale or per-frame correction.'},'per_side':inputs,
 'limits':['Official decoder numerically tests whether MANO output root J0 equals source wrist_xform translation.','UmeTrack wrist is a separate representation and its wrist origin need not equal MANO J0; fixed-map residual is a representation alignment diagnostic, not external hand-pose ground truth.','No mapping from this clip to R1 or ep5 is claimed.']}
path=OUT/'hot3d_mano_j0_decode.json'; path.write_text(json.dumps(out,indent=2)+'\n')
print('wrote',path)
for s in ('left','right'):
 print(s,'J0-trans p95 mm',inputs[s]['decoded_root_J0_minus_wrist_xform_translation_mm']['p95'],'map holdout pos p95 mm',inputs[s]['same_side_MANO_J0_to_UmeTrack_frozen_SE3_holdout_50_149']['translation_error_mm']['p95'],'rot p95 deg',inputs[s]['same_side_MANO_J0_to_UmeTrack_frozen_SE3_holdout_50_149']['orientation_error_deg']['p95'])