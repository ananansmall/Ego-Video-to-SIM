"""Fixed-base R1 IK with scene collision residuals, isolated to this experiment."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT=ROOT/'examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab'
PKG=OUT/'B/package'
sys.path.insert(0,str(ROOT/'scripts'))
from cb_large_range_sim import _build_scene,bp,rg
from clearance_audit import shape_vertices
import large_range_track as lrt

def obj_spheres(mesh_path, count=4):
    mesh=trimesh.load(mesh_path,force='mesh',process=False)
    v=np.asarray(mesh.vertices,float)
    center=v.mean(0); _,_,vh=np.linalg.svd(v-center,full_matrices=False)
    axis=vh[0]
    proj=(v-center)@axis
    edges=np.linspace(float(proj.min()),float(proj.max()),count+1)
    spheres=[]
    for i in range(count):
        lo,hi=edges[i],edges[i+1]
        pad=.06*(hi-lo)
        pts=v[(proj>=lo-pad)&(proj<=hi+pad)]
        if not len(pts): continue
        c=pts.mean(0); r=float(np.linalg.norm(pts-c,axis=1).max())+.004
        spheres.append((c,r))
    return spheres

def obstacle_trees(mesh_dir):
    np.random.seed(0)
    trees={}
    for name in ('table','chair','desk'):
        mesh=trimesh.load(mesh_dir/f'{name}.obj',force='mesh',process=False)
        pts,_=trimesh.sample.sample_surface(mesh,12000)
        pts=np.vstack([pts,np.asarray(mesh.vertices,float)])
        trees[name]=cKDTree(pts)
    return trees

def collision_spheres(robot):
    out=[]
    for link in robot.get_links():
        name=link.entity.get_name()
        for j,sh in enumerate(link.get_collision_shapes()):
            pts=shape_vertices(sh)
            if pts is None or len(pts)==0: continue
            center=np.asarray(pts,float).mean(0)
            radius=float(np.linalg.norm(np.asarray(pts,float)-center,axis=1).max())
            local=sh.get_local_pose().to_transformation_matrix()
            out.append((name,j,link,local,center,radius))
    if not out: raise RuntimeError('robot has no usable collision shapes')
    return out

def pose_matrix(p,R):
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=p;return T

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--first',type=int,default=0);ap.add_argument('--last',type=int,default=591)
    ap.add_argument('--out',type=Path,default=OUT/'B/plan')
    ap.add_argument('--margin-mm',type=float,default=20.0)
    ap.add_argument('--weight',type=float,default=42.0)
    ap.add_argument('--max-nfev',type=int,default=45)
    args=ap.parse_args()
    if not (0<=args.first<=args.last<=591) or args.margin_mm<0 or args.weight<=0:
        raise ValueError('invalid frame window or collision settings')
    arrays=np.load(PKG/'paired_targets.npz',allow_pickle=False)
    arrays={k:arrays[k] for k in arrays.files}
    frames=np.asarray(arrays['src_frames'],int)
    if not np.array_equal(frames,np.arange(592)): raise ValueError('expected F0-F591')
    package_meta=json.loads((PKG/'geometry.json').read_text())
    with np.load(OUT/'A/plan/ik_plan.npz',allow_pickle=False) as z:
        plan_a={k:z[k] for k in z.files}
    with np.load(OUT/'A/physics/exec_trace.npz',allow_pickle=False) as z:
        trace_a={k:z[k] for k in z.files}
    if (not np.array_equal(plan_a['source_frames'],frames)
            or str(plan_a['package_sha256'])!='108ee9949f761531e6db018562759a569d43a669ef42bd0012c4312aababd22f'):
        raise ValueError('A control plan does not match the frozen route-C package')
    if not np.array_equal(arrays['T_world_pad'] @ arrays['T_pad_object'],arrays['T_world_object']):
        if not np.allclose(arrays['T_world_pad'] @ arrays['T_pad_object'],arrays['T_world_object'],atol=1e-8):
            raise ValueError('pad/object relation changed in frozen package')
    scene,robot=_build_scene()
    joints=robot.get_active_joints(); ji={j.get_name():i for i,j in enumerate(joints)}
    arm=[ji[f'right_arm_joint{i}'] for i in range(1,7)]
    arm += [ji[f'torso_joint{i}'] for i in range(1,5)]
    fingers=[ji['right_gripper_finger_joint1'],ji['right_gripper_finger_joint2']]
    left=[ji[f'left_arm_joint{i}'] for i in range(1,7)]
    q0=robot.get_qpos();q0[left]=rg.R1_LEFT_START
    q0[[ji['left_gripper_finger_joint1'],ji['left_gripper_finger_joint2']]]=.045
    robot.set_qpos(q0)
    lim=np.vstack((bp._limits('right'),[joints[i].get_limits()[0] for i in arm[6:]]))
    base_lock=np.asarray(plan_a['base_se2'],float)
    if base_lock.shape!=(len(frames),3): raise ValueError('A base plan has wrong shape')
    target=arrays['T_world_pad']; pair=arrays['T_pad_object']
    tgt=list(zip(target[:,:3,3],target[:,:3,:3]))
    supports=package_meta['supports']
    trees=obstacle_trees(PKG/'scene_assets')
    robot_spheres=collision_spheres(robot)
    bottle_spheres=obj_spheres(PKG/'case_collision.obj')
    # Object repulsion is active only where A has bilateral contact, is above
    # its expected support, and lies in one of the reviewed carry windows.
    mesh=trimesh.load(PKG/'case_collision.obj',force='mesh',process=False)
    obj_v=np.asarray(mesh.vertices,float)
    bilateral=np.asarray(trace_a['bilateral'])>0
    actual_obj=np.asarray(trace_a['actual_object'])
    hold=np.zeros(len(frames),bool);ignore_support=np.full(len(frames),'',dtype='U8')
    for k,f in enumerate(frames):
        O=actual_obj[k]
        bottom=float((obj_v@O[2,:3]+O[2,3]).min())
        support_z=None
        if 42<=f<=155: support_z=float(supports['desk']['center'][2])
        elif 229<=f<570: support_z=float(supports['table']['center'][2])
        if support_z is not None and bilateral[k] and bottom>support_z+.001:
            hold[k]=True
        if 156<=f<=221: ignore_support[k]='table'
        elif f>=570: ignore_support[k]='chair'
    if not hold.any(): raise RuntimeError('A trace has no verified held frames')
    # A has only collision-geometry shapes; one enclosing sphere per shape is
    # deliberately conservative. Scene surfaces are sampled at 12k points per
    # mesh; the 20 mm clearance margin exceeds sampling quantization.
    margin=args.margin_mm/1000.
    pitch_limit=np.radians(np.asarray(package_meta['torso_pitch_limit_deg'],float)-
                           np.asarray(package_meta.get('torso_pitch_tracking_margin_deg',[0,0,0]),float))
    q_pref=np.r_[lim[:6].mean(1),np.zeros(4)]
    w_pos,w_ori,w_posture,w_limit,w_cont=42.,4.,.15,.5,.7
    limit_margin=np.radians(12.)
    id_to_link={l.entity.get_name():l for l in robot.get_links()}
    indices=np.arange(args.first,args.last+1)
    prev=(np.asarray(plan_a['arm_joint_targets'][args.first-1],float)
          if args.first>0 else None)
    q_out=[]; per=[]
    def evaluate(q,k,need_metrics=False):
        b=base_lock[k]
        robot.set_root_pose(bp.se2_pose(*b))
        p,R=bp._gripper_pad_fk(robot,'right',arm,q)
        pad=pose_matrix(p,R)
        centers_by_link={}
        all_clear=[]; upper_clear=[]; arm_clear=[]
        for name,j,link,local,c,r in robot_spheres:
            M=link.get_entity_pose().to_transformation_matrix()@local
            wc=(M@np.r_[c,1.])[:3]
            ds={support:float(tree.query(wc,k=1)[0])-r for support,tree in trees.items()}
            d=min(ds.values()); all_clear.append(d)
            if not (name=='base_link' or name.startswith('wheel_motor_link') or name.startswith('steer_motor_link')):
                upper_clear.append(d)
            if 'arm' in name or name.startswith('torso_link'):
                arm_clear.append(d)
            centers_by_link.setdefault(name,[]).append(d)
        object_clear=[]
        if hold[k]:
            O=pad@pair[k]
            for c,r in bottle_spheres:
                wc=(O@np.r_[c,1.])[:3]
                for support,tree in trees.items():
                    if support==ignore_support[k]: continue
                    object_clear.append(float(tree.query(wc,k=1)[0])-r)
        pe=float(np.linalg.norm(p-target[k,:3,3])*1000)
        cosine=(np.trace(target[k,:3,:3].T@R)-1.)/2.
        oe=float(np.degrees(np.arccos(np.clip(cosine,-1.,1.))))
        metrics={'source_frame':int(frames[k]),'pad_position_error_mm':pe,'pad_orientation_error_deg':oe,
                 'min_robot_sphere_clearance_mm':min(all_clear)*1000,
                 'min_upper_body_clearance_mm':min(upper_clear)*1000 if upper_clear else '',
                 'min_arm_torso_clearance_mm':min(arm_clear)*1000 if arm_clear else '',
                 'min_held_case_clearance_mm':min(object_clear)*1000 if object_clear else '',
                 'held_object_constraint_active':int(hold[k]),
                 'torso_pitch_1_deg':float(np.degrees(lrt.torso_link_pitch(q[6:9])[0])),
                 'torso_pitch_2_deg':float(np.degrees(lrt.torso_link_pitch(q[6:9])[1])),
                 'torso_pitch_3_deg':float(np.degrees(lrt.torso_link_pitch(q[6:9])[2]))}
        for name,ds in centers_by_link.items(): metrics['link_'+name+'_clearance_mm']=min(ds)*1000
        return p,R,np.array(all_clear),np.array(object_clear),metrics
    for k in indices:
        lo,hi=lim[:,0].copy(),lim[:,1].copy()
        if prev is not None:
            step=np.radians(10.)
            lo=np.maximum(lo,prev-step);hi=np.minimum(hi,prev+step)
        if np.any(lo>hi): raise RuntimeError(f'empty joint step bounds at frame {k}')
        # Encode first three torso-link pitches into their feasible unit cube,
        # matching the repository WBC's hard torso-pitch bounds.
        def encode(q):
            y=q.copy();y[6:9]=lrt.torso_pitch_coordinates(q[6:9],lo[6:9],hi[6:9],pitch_limit,encode=True);return y
        def decode(y):
            q=y.copy();q[6:9]=lrt.torso_pitch_coordinates(y[6:9],lo[6:9],hi[6:9],pitch_limit);return q
        lower,upper=lo.copy(),hi.copy();lower[6:9]=0.;upper[6:9]=1.
        seed=np.asarray(plan_a['arm_joint_targets'][k],float) if prev is None else prev.copy()
        seed=np.clip(seed,lo+1e-8,hi-1e-8)
        y0=np.clip(encode(seed),lower+1e-7,upper-1e-7)
        p0,R0=tgt[k]
        def residual(y):
            q=decode(y)
            p,R,robot_clear,obj_clear,_=evaluate(q,k)
            parts=[w_pos*(p-p0),w_ori*(R-R0).reshape(-1),w_posture*(q-q_pref)]
            below=np.maximum(0.,(lim[:,0]+limit_margin)-q)
            above=np.maximum(0.,q-(lim[:,1]-limit_margin))
            parts.append(w_limit*np.r_[below,above])
            if prev is not None: parts.append(w_cont*(q-prev))
            parts.append(args.weight*np.maximum(0.,margin-robot_clear))
            if hold[k]: parts.append(args.weight*np.maximum(0.,margin-obj_clear))
            else: parts.append(np.zeros(len(bottle_spheres)*max(1,len(trees)-1)))
            return np.concatenate(parts)
        fit=least_squares(residual,y0,bounds=(lower,upper),method='trf',diff_step=1e-4,
                          xtol=1e-4,ftol=1e-4,gtol=1e-4,max_nfev=args.max_nfev)
        q=decode(fit.x)
        _,_,_,_,metric=evaluate(q,k,True)
        metric.update(optimizer_nfev=int(fit.nfev),optimizer_cost=float(fit.cost),
                      obstacle_margin_mm=args.margin_mm,obstacle_weight=args.weight)
        q_out.append(q);per.append(metric);prev=q
        if (len(q_out)%10==0) or k==indices[-1]:
            print(f'frame {frames[k]}: pos={metric["pad_position_error_mm"]:.1f}mm ori={metric["pad_orientation_error_deg"]:.1f}deg '
                  f'arm_clear={metric["min_arm_torso_clearance_mm"]:.1f}mm obj={metric["min_held_case_clearance_mm"]}mm nfev={fit.nfev}',flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    q_out=np.asarray(q_out);base_out=base_lock[indices]
    if args.first==0 and args.last==591:
        names=np.asarray(plan_a['joint_names']); q_all=q_out
        joint_margin=np.degrees(np.minimum(q_all-lim[:,0],lim[:,1]-q_all))
        np.savez_compressed(args.out/'ik_plan.npz',source_frames=frames,package_sha256=plan_a['package_sha256'],
                            base_lead_s=plan_a['base_lead_s'],base_se2=base_lock,arm_joint_indices=plan_a['arm_joint_indices'],
                            arm_joint_targets=q_all,position_error_mm=np.asarray([x['pad_position_error_mm'] for x in per]),
                            orientation_error_deg=np.asarray([x['pad_orientation_error_deg'] for x in per]),
                            joint_names=names,joint_limits_rad=lim,joint_margin_deg=joint_margin,
                            base_station=plan_a['base_station'])
    else:
        np.savez_compressed(args.out/'ik_plan_window.npz',source_frames=frames[indices],base_se2=base_out,
                            arm_joint_targets=q_out,position_error_mm=np.asarray([x['pad_position_error_mm'] for x in per]),
                            orientation_error_deg=np.asarray([x['pad_orientation_error_deg'] for x in per]))
    fields=[]
    for row in per:
        for f in row:
            if f not in fields: fields.append(f)
    with (args.out/'planned_clearance.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(per)
    summary={'window_source_frames':[int(frames[args.first]),int(frames[args.last])],
             'frames':len(indices),'held_object_constraint_frames':int(hold[indices].sum()),
             'collision_shape_spheres_per_robot':len(robot_spheres),'held_case_spheres':len(bottle_spheres),
             'static_scene_sample_points_per_support':12000,'obstacle_margin_mm':args.margin_mm,
             'obstacle_weight':args.weight,'max_nfev':args.max_nfev,
             'planned_pad_position_p95_mm':float(np.quantile([x['pad_position_error_mm'] for x in per],.95)),
             'planned_pad_orientation_p95_deg':float(np.quantile([x['pad_orientation_error_deg'] for x in per],.95)),
             'planned_min_arm_torso_clearance_mm':float(min(x['min_arm_torso_clearance_mm'] for x in per)),
             'planned_min_held_case_clearance_mm':float(min(x['min_held_case_clearance_mm'] for x in per if x['min_held_case_clearance_mm']!='')) if any(x['min_held_case_clearance_mm']!='' for x in per) else None,
             'base_locked_to_A_plan_max_abs_delta':float(np.max(np.abs(base_out-base_lock[indices]))),
             'sphere_approximation':'one conservative bounding sphere per available convex collision shape; 4 PCA-bin spheres for bottle; discrete planning frame evaluation.'}
    (args.out/'plan_metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
