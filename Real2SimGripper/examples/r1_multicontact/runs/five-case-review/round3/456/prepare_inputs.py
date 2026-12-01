"""Bind published source windows to the native-v2 registered robot retarget."""
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np

root=Path.cwd()
out=Path(__file__).resolve().parent
runs=root/'examples/r1_multicontact/runs'
pf=runs/'five-case-review/round2/pair-fix/456'
trace=root/'examples/456483158-mobile-grasp/runs/stage0-consolidation-v1/stage0/stage0_trace.npz'
template=runs/'contact-policy-20261117/headset/package-world-base-v2'
video=root/'examples/456483158.mp4'
manifest=json.loads((trace.parent/'manifest.json').read_text())
old=Path(manifest['retarget']['pair_npz'])
bridge=pf/'pair-agile-retarget'
src=pf/'agile-fixed-v2/aligned'
def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def record(p):
    return dict(path=str(p),sha256=digest(p))
a,b=[np.load(p,allow_pickle=False) for p in (old,bridge/'paired_targets.npz')]
g,h=[json.loads(p.read_text()) for p in (Path(manifest['gravity']['calibration_reference']),bridge/'geometry.json')]
assert all(g[k]==h[k] for k in ('scene_scale','scene_translation','scene_rotation'))
assert all(np.array_equal(a[k][:len(b[k])],b[k]) for k in ('R_c2w','t_c2w','src_frames'))
geom=json.loads((template/'geometry.json').read_text())
assert manifest['assets']['object_mesh_sha256']==geom['provenance']['case_mesh_sha256']
assert digest(old)==geom['provenance']['frozen_pair_sha256']
native_digest={n:digest(src/n) for n in ('object_poses.npz','optimized_mano_joints.npz','camera_data.npz')}
prior={line.split()[1]:line.split()[0] for line in (pf/'output_sha256.txt').read_text().splitlines()}
for name,key in [('object_poses.npz','object_poses'),('camera_data.npz','camera_data'),('optimized_mano_joints.npz','optimized_mano_joints')]:
    assert prior['agile_fixed_v2_'+key]==native_digest[name]
assert digest(bridge/'paired_targets.npz')==prior['pair_agile_retarget_npz']
sys.path.insert(0,str(root/'scripts'))
from cb_large_range_sim import rg
pad=b['T_world_gripper'].copy()
pad[:,:3,3]+=rg.PAD_FWD*pad[:,:3,0]
refined=np.load(pf/'pair-fixed/paired_targets.npz',allow_pickle=False)
assert np.array_equal(pad,refined['T_world_pad_retarget']) and np.array_equal(b['grip'],refined['grip_retarget'])
reg=dict(source_Stage0=record(trace),stage0_source_manifest=record(trace.parent/'manifest.json'),stage0_source_pair=record(old),stage0_world_calibration=record(Path(manifest['gravity']['calibration_reference'])),v2_world_calibration=record(bridge/'geometry.json'),registered_bridge=record(bridge/'paired_targets.npz'),published_window_ledger=record(pf/'windows.json'),native_hashes=native_digest,registration_check='286 matching source frames F0..285, shared world camera extrinsics R_c2w and t_c2w exactly equal on every row; RAS world rotation/translation/scale identical.',object_alias='case and headset_case identify the same original metric mesh SHA and the same source pair SHA',template_mesh_sha256=geom['provenance']['case_mesh_sha256'],native_v2_mesh_scale=h['mesh_scale'],stage0_mesh_scale=g['mesh_scale'],coverage='20 sparse Stage0 object anchors (15 source-frame spacing), others filled. Stage0 hand flag is a valid dense-track flag; selected contact evidence matches real native AGILE anchor IDs.',correction='World T_world_gripper from native registered SVD + calibrated PAD_FWD on local X, native gripper widths, native registered object poses. No refine_contact_windows solver commands used.',weight='Raised-cosine from published window boundary to first/last source evidence; compile_stage2_contact_windows.contact_patch formula.',stage0_base_yaw_convention='world')
(out/'world_registration.json').write_text(json.dumps(reg,indent=2)+'\n')
spec=dict(source_video_sha256=digest(video),stage0_sha256=digest(trace),template_pair_sha256=digest(template/'paired_targets.npz'),world_registration_evidence='world_registration.json',world_registration_sha256=digest(out/'world_registration.json'),stage0_base_yaw_convention='world',object_id_aliases={'case':'headset_case'},windows=[])
assert spec['source_video_sha256']==manifest['source_video_sha256']==geom['provenance']['source_video_sha256']
s=np.load(trace)
for w in json.loads((pf/'windows.json').read_text())['windows']:
    f=b['src_frames']
    mask=(f>=w['first_frame'])&(f<=w['last_frame'])
    ids=f[mask];anchors=np.array(w['contact_evidence_frames'])
    assert np.isin(anchors,b['source_anchor_frames']).all() and np.isin(anchors,s['src_frames'][s['hand_observed']&s['object_observed']]).all()
    edge=np.minimum((ids-ids[0])/(anchors.min()-ids[0]),(ids[-1]-ids)/(ids[-1]-anchors.max()))
    weight=.5-.5*np.cos(np.pi*edge.clip(0,1))
    name=w['window_id']+'.npz'
    np.savez_compressed(out/name,source_frames=ids,object_id=np.array(w['object_id']),T_world_pad=pad[mask],T_world_object=b['T_world_object'][mask],grip=b['grip'][mask],weight=weight)
    w.update(correction=name,correction_sha256=digest(out/name),native_aligned=os.path.relpath(src,out),native_sha256=native_digest)
    spec['windows'].append(w)
(out/'agile_windows.json').write_text(json.dumps(spec,indent=2,ensure_ascii=False)+'\n')
(out/'inputs.json').write_text(json.dumps(dict(video=str(video),stage0=str(trace),template=str(template),runner_args='--contact-policy'),indent=2)+'\n')
