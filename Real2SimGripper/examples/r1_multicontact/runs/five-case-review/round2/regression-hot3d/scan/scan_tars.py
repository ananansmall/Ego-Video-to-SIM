"""Scan HOT3D train_aria tars for clips with visible support->grasp->carry->release on a tracked object.
v2: fix tail-stationary bug (sstat[149] never set) + windowed range criterion."""
import json, sys, tarfile, numpy as np

MESH_IDS={8,11,12,17,18,19,25}
WIN=15; STAT_M=0.015

def parse_tar(path):
    per_obj={}; names={}
    hands_l=np.full((150,3),np.nan); hands_r=np.full((150,3),np.nan)
    n_frames=0
    try:
        with tarfile.open(path) as tar:
            for m in tar:
                n=m.name
                if n.endswith(".objects.json"):
                    f=int(n[:6]); n_frames=max(n_frames,f+1)
                    try: o=json.load(tar.extractfile(m))
                    except Exception: continue
                    for g,items in o.items():
                        for it in items:
                            try: bid=int(it["object_bop_id"])
                            except Exception: continue
                            t=np.asarray(it["T_world_from_object"]["translation_xyz"],float)
                            v=it.get("visibilities_modeled",{})
                            d=per_obj.setdefault(bid,{"t":{},"v":{}})
                            d["t"][f]=t; d["v"][f]=v.get("214-1",0.0)
                            names[bid]=it.get("object_name","?")
                elif n.endswith(".hands.json"):
                    f=int(n[:6])
                    try: h=json.load(tar.extractfile(m))
                    except Exception: continue
                    for side,arr in (("left",hands_l),("right",hands_r)):
                        hs=h.get(side)
                        if not hs: continue
                        u=hs.get("umetrack_pose")
                        if u: arr[f]=u["T_world_from_wrist"]["translation_xyz"]
    except Exception as e:
        return {"error":f"{type(e).__name__}: {e}","path":path}
    if n_frames<100: return {"error":"short","path":path,"frames":n_frames}
    dt=1/30.; idx=np.arange(150)
    cands=[]
    for bid,d in per_obj.items():
        if len(d["t"])<100: continue
        P=np.full((150,3),np.nan); V=np.zeros(150)
        for f,t in d["t"].items(): P[f]=t
        for f,v in d["v"].items(): V[f]=v
        good=~np.isnan(P[:,0])
        cov=good.mean()
        if cov<0.8: continue
        Pf=np.stack([np.interp(idx,np.flatnonzero(good),P[good,k]) for k in range(3)],1)
        # windowed displacement from anchor over next WIN frames
        stat=np.zeros(150,bool)
        for f in range(150):
            a=min(f,149-WIN)
            if np.nanmax(np.linalg.norm(Pf[a:a+WIN+1]-Pf[a],axis=1))<STAT_M: stat[f]=True
        lead=0
        while lead<150 and stat[lead]: lead+=1
        tail=0
        while tail<149 and stat[149-tail]: tail+=1
        tail+=1
        if lead<20 or tail<20 or lead+tail>=150: continue
        move=good.copy(); move[:max(lead-3,0)]=False; move[min(150,150-tail+3):]=False
        if move.sum()<12: continue
        sp=np.linalg.norm(np.diff(Pf,axis=0),axis=1)/dt
        peak=np.nanmax(np.where(move[:149],sp,np.nan))
        if not (peak>0.15): continue
        disp=np.linalg.norm(Pf[np.flatnonzero(good)[-1]]-Pf[np.flatnonzero(good)[0]])
        if disp<0.08: continue
        def hd(f):
            ds=[]
            if not np.isnan(hands_l[f,0]): ds.append(np.linalg.norm(hands_l[f]-Pf[f]))
            if not np.isnan(hands_r[f,0]): ds.append(np.linalg.norm(hands_r[f]-Pf[f]))
            return min(ds) if ds else np.nan
        gwin=range(max(0,lead-5),min(150,lead+25))
        d_grasp=np.nanmin([hd(f) for f in gwin]) if len(list(gwin)) else np.nan
        rwin=range(max(0,150-tail),150)
        d_rel=np.nanmedian([hd(f) for f in rwin]) if len(list(rwin)) else np.nan
        visg=V[max(0,lead-5):lead+25].mean(); visr=V[150-tail:].mean()
        z_start=Pf[:lead,2].mean(); z_carry=np.nanmax(np.where(move,Pf[:,2],np.nan))
        cands.append({
            "bop_id":bid,"name":names.get(bid,"?"),"cov":float(cov),
            "lead_stat_frames":int(lead),"tail_stat_frames":int(tail),
            "peak_speed":float(peak),"disp_m":float(disp),
            "d_grasp_m":None if np.isnan(d_grasp) else float(d_grasp),
            "d_release_m":None if np.isnan(d_rel) else float(d_rel),
            "vis_grasp":float(visg),"vis_tail":float(visr),
            "z_start":float(z_start),
            "z_carry_max":None if np.isnan(z_carry) else float(z_carry),
            "mesh":bid in MESH_IDS,
            "pos0":[float(x) for x in Pf[0]],"pos_end":[float(x) for x in Pf[min(149,150-tail//2)]],
        })
    return {"path":path,"frames":n_frames,"candidates":cands}

if __name__=="__main__":
    print(json.dumps(parse_tar(sys.argv[1])))
