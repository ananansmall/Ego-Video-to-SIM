exec(open('audit_registration.py').read().split('results={}')[0])
from scipy.linalg import lstsq
s0,R0,t0=free_similarity(ras_C[train],m_C[train])
pre=Rotation.from_matrix(R0@upright.T).as_euler('zyx')[0]
unit=np.eye(3)

def solve(x, calib, use_ground):
    rot=Rotation.from_rotvec(z*x[0]).as_matrix()@upright
    ra=ras_C @ rot.T
    camera_fix=Rotation.from_matrix(m_R[calib].transpose(0,2,1)@rot@ras_R[calib]).mean().as_matrix()
    # s*ras_C_R+t = tracker_C + tracker_R * lever; enforce floor and regularize the lever.
    D=np.concatenate((ra[calib,:,None],np.broadcast_to(unit,(len(calib),3,3)),-m_R[calib]),axis=2).reshape(-1,7)
    y=m_C[calib].reshape(-1)
    if use_ground:
        floor_height=np.median((floor_medians[:8]@rot.T)[:,2])
        ground=np.array([[floor_height,0,0,1,0,0,0]])
        D=np.r_[D,4*ground]; y=np.r_[y,0.]
    prior=np.c_[np.zeros((3,4)),.25*unit]
    val=lstsq(np.r_[D,prior],np.r_[y,.25*attach_t])[0]
    s,t,lever=val[0],val[1:4],val[4:]
    e=s*ra+t-m_C-np.einsum('fij,j->fi',m_R,lever)
    angle=Rotation.from_matrix((m_R@camera_fix).transpose(0,2,1)@rot@ras_R).as_rotvec()
    return e,angle,s,t,lever,rot,camera_fix

for keep in [False,True]:
    for span in ['all','local']:
        fit_train=train if span=='all' else np.intersect1d(train,np.flatnonzero((frames>=280)&(frames<=825)))
        def residual(x):
            e,a,*_=solve(x,fit_train,keep)
            return np.r_[e[fit_train].ravel(),.15*a[fit_train].ravel()]
        out=least_squares(residual,[pre],loss='soft_l1',f_scale=.02)
        e,a,s,t,lever,rot,camera_fix=solve(out.x,fit_train,keep)
        heldlocal=np.intersect1d(held,interaction)
        n=lambda v,ix:float(np.quantile(np.linalg.norm(v[ix],axis=1),.95))
        print('ground',keep,'span',span,'s',s,'lever',lever,'held local mm/deg',n(e,heldlocal)*1000,np.degrees(n(a,heldlocal)),'held global mm/deg',n(e,held)*1000,np.degrees(n(a,held)),
        'floor local z',float(np.median((s*(floor_medians[:8]@rot.T)+t)[:,2])))
        row=dict(ground=keep,span=span,scale=s,lever=lever.tolist(),rotation=rot.tolist(),translation=t.tolist(),camera_mount=camera_fix.tolist(),source_frames=frames.tolist(),position_error_mm=(np.linalg.norm(e,axis=1)*1000).tolist(),orientation_error_deg=np.degrees(np.linalg.norm(a,axis=1)).tolist())
        (run/f'camera_mount_{span}_floor_{int(keep)}.json').write_text(json.dumps(row,indent=2)+'\n')
