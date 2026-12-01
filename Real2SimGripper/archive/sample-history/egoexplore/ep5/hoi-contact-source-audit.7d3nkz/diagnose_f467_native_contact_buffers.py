import json,sys
from pathlib import Path
import numpy as np, torch
AGILE=Path('/cto_studio/linzhengan/mano_ws/AGILE'); sys.path.insert(0,str(AGILE))
from optimization.config.config import Config
from optimization.pipelines.trainer import Runner
from optimization.losses.contact import zbuf_contact_loss_simplified
root=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
audit=root/'examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz'
rd=audit/'agile_f467_contact'
out=rd/'opt_result_cap262144_f24_bin12000_gpu6'
manifest=json.loads((rd/'input_manifest.json').read_text())
values=json.loads((AGILE/'configs/ho3d.json').read_text())
values.update(data_dir=str(rd/'seq'),result_dir=str(out),mano_model_path=str(AGILE/'data/MANO'),
              start_frame=0,end_frame=-1,optimize_object_scale=False,object_feature_loss=False,
              rasterization_image_size=384,rasterization_faces_per_pixel=24,rasterization_max_faces_per_bin=12000)
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(0.22,0)
r=Runner(Config(**values)); r.optimized_obj_scale.requires_grad_(False)
frame=r.trainset[0]; dev=r.device
pose=np.load(out/'aligned/object_poses.npz')
Ts=[np.asarray(manifest['T_camera_from_object'],dtype=np.float64),np.asarray(pose['object_poses_in_cam'][0],dtype=np.float64)]
frame_data=r.prepare_frame_data(0,'object'); K=frame['K'].unsqueeze(0).to(dev); eye=torch.eye(4,device=dev).unsqueeze(0)
G=frame['mano_global_orient'].reshape(-1,3,3)[0].to(dev)
t=torch.as_tensor(np.load(out/'aligned/mano_transforms.npz')['translations'][0],dtype=torch.float32,device=dev)
r.set_hand_base_pose(0,G,t,compute_mano=True)
hm=r.scene_renderer.get_mesh_object('hand')
hj=hm.current_joints.detach().cpu().numpy()
saved=np.load(out/'aligned/optimized_mano_joints.npz')['mano_joints'][0,0]
if hj.shape==(1,21,3): hj=hj[0]
uvgt=frame['mano_joints_2d'].reshape(-1,21,2)[0].detach().cpu().numpy()
Knp=frame['K'].cpu().numpy()
def proj(p):
 return np.c_[Knp[0,0]*p[:,0]/p[:,2]+Knp[0,2],Knp[1,1]*p[:,1]/p[:,2]+Knp[1,2]]
hand=r.render_meshes(camtoworlds=eye,Ks=K,height=970,width=1920,frame_id=0,render_objects=['hand'],hard_rasterization=True)
hz=hand['zbuf'].detach()
hmask=frame_data['hand_mask'].bool(); omask=frame_data['object_mask'].bool()
print('joint_shapes',hj.shape,saved.shape,'joint_repro_mm',float(np.linalg.norm(hj-saved)*1000))
print('rendered_hand_joints_uv_err_p50_p95',np.percentile(np.linalg.norm(proj(hj)-uvgt,axis=1),[50,95]).tolist())
print('mask_counts',int(hmask.sum()),int(omask.sum()),'hand_z_nonzero',int((hz[0,:,:,0]>0).sum()))
for label,T in zip(['initial','final'],Ts):
 R=torch.as_tensor(T[:3,:3],dtype=torch.float32,device=dev); tt=torch.as_tensor(T[:3,3],dtype=torch.float32,device=dev)
 r.set_obj_base_pose(0,R,tt)
 obj=r.render_meshes(camtoworlds=eye,Ks=K,height=970,width=1920,frame_id=0,render_objects=['object'])
 alpha=obj['alpha'][0,...,0]; z=obj['zbuf'][0]
 h_occ= hmask & (alpha>1e-3); o_occ=omask & (hz[0,:,:,0]>0)
 loss,info=zbuf_contact_loss_simplified(hz[0],z,h_occ,o_occ)
 valid=info['debug_color'].abs().sum(-1)>0
 print(label,'object_alpha_px',int((alpha>1e-3).sum()),'hand_mask_obj_alpha_overlap',int(h_occ.sum()),'obj_mask_hand_front_overlap',int(o_occ.sum()),'valid_contact',int(valid.sum()),'loss',float(loss.detach().cpu()),'render_hw',list(alpha.shape),'zbuf_K',int(z.shape[-1]))
