import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_os.path.dirname(_HERE), "compat"))          # scripts/compat/
_RESULTS = _os.path.join(_os.path.dirname(_os.path.dirname(_HERE)), "archive/legacy-root/results")
_CACHE = _os.path.join(_RESULTS, "agentic_optimize_cache.json")
import sys, time, json
sys.path.insert(0, _os.path.dirname(_HERE))
import numpy as np, robotwin_r1_duck_grasp as G
from collision_config import enable_coacd
enable_coacd(G, 0.20, verbose=False)

# 猴子补丁: 让**所有**道具都带静态凸碰撞(不再简化)
_orig = G.create_prop
def all_collide(scene, name, obj_path, pose, collide=False):
    return _orig(scene, name, obj_path, pose, collide=True)
G.create_prop = all_collide
print("[实验] 所有道具均挂静态凸碰撞(不再简化)", flush=True)

BEST={"plate_geom":"geometry_8","base_xy":[0.30,-0.38],"time_scale":3.0,
      "place_hover":0.07,"place_t":0.0,"grip_open_q":0.05}
t0=time.time()
ep=G.build_episode(on_step=None, collect_frames=False, params=BEST)
v,m=ep["verdict"],ep["verdict"]["metrics"]
GT=np.array([-0.06,0.06]); PLATE=np.array([0.18396,0.22788]); EXT=np.array([0.2504,0.2513])
duck=np.asarray(ep["duck_trace"][-1]); off=(duck[:2]-PLATE)/EXT
reas=[r for r in v["reasons"] if r!="released_on_table"]
pe=bool(v["pass"]) or (len(reas)==0 and abs(off[0])<=0.5 and abs(off[1])<=0.5)
print("\n=== RESULT (全道具带碰撞 + COACD0.20) ===")
print("verdict(raw) =", "PASS" if v["pass"] else "FAIL", v["reasons"])
print("pass_eff     =", "PASS" if pe else "FAIL")
print("follow_max   = %.1f mm" % (m.get("follow_max_m",float("nan"))*1000))
print("lift=%.2fcm slip=%.2fcm knock=%.2fcm"%(m["lift_m"]*100,m["hold_slip_m"]*100,m["knock_m"]*100))
print("duck_final   =", np.round(duck,4).tolist())
print("归一化偏移   = [%+.3f, %+.3f]  偏离GT=%.3f"%(off[0],off[1],np.linalg.norm(off-GT)))
print("secs=%d"%int(time.time()-t0))
