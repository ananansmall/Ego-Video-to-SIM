#!/usr/bin/env python
"""round13 global stance reachability search for case 456.

Validates the USER HYPOTHESIS: "the base just needs to be close enough to be
reachable inside the hard torso envelope."  The base x/y/yaw are FREE variables
scanned globally around the object (NOT anchored to the source reference):
  - XY: annulus around the grasp-window target, horizontal radius in [0.30, 1.20] m,
        0.05 m Cartesian step;
  - yaw: +/-45 deg around "facing the target", 10 deg step.
Each stance is solved with solve_wbc_track (base+torso+arm in ONE bounded least
squares), with the HARD torso envelope [12,16,18] deg (torso_pitch=rad(limits),
torso_pitch_relax=False).  This is a *verification* scan, not a soft wall:
  - if any stance has pad residual < 20 mm AND |torso link pitch| <= [12,16,18],
    found=true, best = min residual (tie: flatter torso);
  - otherwise it outputs the distance->residual/torso Pareto and the closest
    stance that stays inside the envelope.

Scale note: grasp window F75-88 is static in the pair (pad & object are frozen
there), so the hardest row is one constant pose -> 1-frame solve per stance is
faithful and keeps the 0.05 m x 10-yaw annulus scan tractable (~17k solves).

Usage: boundingst python stance_search_global.py <case> <pair_dir> <out_dir>
"""
import json
import os
import sys
import time
import numpy as np

CASE = sys.argv[1] if len(sys.argv) > 1 else "456"
PAIR_DIR = sys.argv[2] if len(sys.argv) > 2 else (
    "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/"
    "five-case-review/round9/shared-stage2.AGM8D5/456/input/pair")
OUT_DIR = sys.argv[3] if len(sys.argv) > 3 else (
    f"/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/"
    f"five-case-review/round13/{CASE}")

REPO = "/cto_studio/linzhengan/3d_ws/Real2SimGripper"
sys.path.insert(0, REPO + "/scripts")
from cb_large_range_sim import _build_scene, bp, lrt, rg  # noqa: E402

PITCH_LIM = np.array([12.0, 16.0, 18.0])          # hard torso envelope (deg)
POS_THR_MM = 20.0                                  # residual gate (mm)
R_MIN, R_MAX, XY_STEP = 0.30, 1.20, 0.05           # annulus (m)
YAW_HALF, YAW_STEP = 45.0, 10.0                    # yaw sweep around facing (deg)
N_LOCAL, N_RAND, MAX_NFEV = 1, 0, 35               # cheap single-seed solve

os.makedirs(OUT_DIR, exist_ok=True)

# smoke-test override: limit how many cells the scan evaluates (end-to-end check)
MAX_CELLS = int(os.environ.get("R13_MAX_CELLS", "0")) or None

# ---- load pair ----
pair_npz = os.path.join(PAIR_DIR, "paired_targets.npz")
t = np.load(pair_npz, allow_pickle=False)
pad = np.asarray(t["T_world_pad"], float)
frames = np.asarray(t["src_frames"], int)
obj = np.asarray(t["T_world_object"], float)

# grasp window F75-88 (anchor_first=75 from manifest transition_zones entry)
i0 = int(np.searchsorted(frames, 75))
i1 = int(np.searchsorted(frames, 88))
win = slice(i0, i1 + 1)
pad_win = pad[win]
n_rows = i1 - i0 + 1
if float(np.ptp(pad_win[:, :3, 3], axis=0).max()) > 1e-6 or float(np.ptp(obj[win][:, :3, 3], axis=0).max()) > 1e-6:
    print("WARNING: grasp window F75-88 is NOT static; conservative 1-row is invalid",
          file=sys.stderr)
# hardest row = the single static pose (or the farthest from any candidate base)
tgt_p = pad_win[:, :3, 3].mean(0)
tgt_R = pad_win[0, :3, :3]
obj_center = obj[win][:, :3, 3].mean(0)
print(f"case={CASE} window F75-88 static rows={n_rows} pad_target={np.round(tgt_p,4)} "
      f"obj_center={np.round(obj_center,4)}", flush=True)

# ---- scene / robot ----
scene, robot = _build_scene(planar_base=True)
joints = robot.get_active_joints()
ji = {j.get_name(): jj for jj, j in enumerate(joints)}
arm = [ji[f"right_arm_joint{jj}"] for jj in range(1, 7)] + [ji[f"torso_joint{jj}"] for jj in range(1, 5)]
limits = np.vstack((bp._limits("right"),
                    [joints[ji[f"torso_joint{jj}"]].get_limits()[0] for jj in range(1, 5)]))
q = robot.get_qpos()
q[[ji[f"left_arm_joint{jj}"] for jj in range(1, 7)]] = rg.R1_LEFT_START
robot.set_qpos(q)
assert len(arm) == 10, f"expected 6 arm + 4 torso joints, got {len(arm)}"

meta = json.load(open(os.path.join(PAIR_DIR, "geometry.json")))
arm_seed = np.asarray(meta["ik_initial_arm_seed_rad"], float)[:10]
env_seed = np.radians(PITCH_LIM)  # hard envelope for the seed too
try:
    arm_seed[6:9] = lrt.torso_pitch_coordinates(arm_seed[6:9], limits[6:9, 0],
                                                limits[6:9, 1], env_seed)
except Exception:
    pass
initial_seed = np.r_[0., 0., 0., arm_seed]
q_neutral = np.r_[limits[:6].mean(1), np.zeros(4)]

R1P = np.asarray(rg.R1_BASE_P, float)


def solve_one(bx, by, byaw):
    """bx/by/byaw = APSE world stance (bx/by additive to R1_BASE_P xy, byaw world heading)."""
    # convert: solver ref_dx/ref_dy are offsets from R1_BASE_P; yaw absolute world.
    t0 = time.time()
    sol = lrt.solve_wbc_track(
        robot, "right", arm, limits,
        np.full(1, bx - R1P[0]), np.full(1, by - R1P[1]),
        [(tgt_p, tgt_R)], tgt_p[None],
        bp.se2_pose, bp._gripper_pad_fk,
        ref_yaw=np.full(1, byaw), n_local=N_LOCAL, n_rand=N_RAND, max_nfev=MAX_NFEV,
        base_range=0.02, yaw_max=np.radians(3.), base_step_max=.02,
        joint_step_max=10., w_pos=42., w_ori=4., w_base=3., w_yaw=.8,
        w_bcont=4., w_cont=1.5, w_limit=.5, w_posture=.15,
        q_neutral=q_neutral, initial_seed=initial_seed,
        torso_pitch=np.radians(PITCH_LIM), torso_pitch_relax=False,
        optimize_continuity=False)
    dt = time.time() - t0
    base_out, arm_out, pos_err, ori_err = sol
    # absolute torso link pitch from raw joints
    pitch_abs = np.abs(lrt.torso_link_pitch(arm_out[0, 6:9]))
    env_ok = bool(np.all(pitch_abs <= PITCH_LIM + 1e-9))
    pe = float(np.max(pos_err))
    oe = float(np.max(ori_err))
    # resolved base position (world): base_out = [ref+dx, ref+dy, yaw]
    bx_s = base_out[0, 0] + R1P[0]
    by_s = base_out[0, 1] + R1P[1]
    byaw_s = float(base_out[0, 2])
    return dict(dt=dt, bx=bx_s, by=by_s, byaw=byaw_s, pos_err_mm=pe, ori_err_deg=oe,
                pitch_deg=[float(np.degrees(p)) for p in pitch_abs],
                env_ok=env_ok)


# ---- global scan grid ----
ox, oy = tgt_p[0], tgt_p[1]  # reach target center (pad)
rng_grid = np.arange(-R_MAX, R_MAX + XY_STEP / 2, XY_STEP)
cells = []
for bx in rng_grid:
    for by in rng_grid:
        r = np.hypot(bx - ox, by - oy)
        if R_MIN - 1e-9 <= r <= R_MAX + 1e-9:
            cells.append((bx, by))
print(f"XY cells in annulus [{R_MIN},{R_MAX}] step {XY_STEP}: {len(cells)} cells", flush=True)

# scan all cells x all yaws
t_start = time.time()
rows = []
n_ok_env = 0
n_pass = 0
LOG = os.path.join(OUT_DIR, "scan_progress.log")
with open(LOG, "w") as lf:
    for ci, (bx, by) in enumerate(cells):
        if MAX_CELLS is not None and ci >= MAX_CELLS:
            break
        # Facing yaw: robot's arm/forward points at the target.  Empirically
        # confirmed: object due +x of base -> good yaw = -90 deg, so
        # yaw_face = atan2(dy, dx) - 90deg with (dx,dy) = object - base.
        dx, dy = ox - bx, oy - by
        yaw_face = float(np.arctan2(dy, dx) - np.pi / 2.0)
        for yd in np.deg2rad(np.arange(-YAW_HALF, YAW_HALF + 1e-9, YAW_STEP)):
            byaw = yaw_face + yd
            r = solve_one(bx, by, byaw)
            env_ok, pe = r["env_ok"], r["pos_err_mm"]
            rows.append(dict(cx=bx, cy=by, cdist=float(np.hypot(bx - ox, by - oy)),
                             cface_deg=float(np.degrees(yaw_face)), yd_deg=float(np.degrees(yd)),
                             world=dict(bx=r["bx"], by=r["by"], byaw=r["byaw"]),
                             pos_err_mm=pe, ori_err_deg=r["ori_err_deg"],
                             pitch_deg=r["pitch_deg"], env_ok=env_ok))
            n_ok_env += int(env_ok)
            n_pass += int(env_ok and pe < POS_THR_MM)
        if (ci + 1) % 250 == 0 or (ci + 1) == len(cells):
            el = time.time() - t_start
            lf.write(f"{ci+1}/{len(cells)} cells  elapsed={el:.0f}s "
                     f"env_ok={n_ok_env} pass={n_pass}\n")
            lf.flush()
            print(f"{ci+1}/{len(cells)} cells  elapsed={el:.0f}s  env_ok={n_ok_env} "
                  f"pass={n_pass}", flush=True)

# ---- re-find unevaluated solved poses close to a hit: gather stats ----
np.savez(os.path.join(OUT_DIR, "scan_all.npz"),
         rows=np.asarray([
             np.array([r["cdist"], r["pos_err_mm"], r["ori_err_deg"],
                       r["pitch_deg"][0], r["pitch_deg"][1], r["pitch_deg"][2],
                       int(r["env_ok"]), r["world"]["bx"], r["world"]["by"], r["world"]["byaw"]])
             for r in rows]))

# ---- selection ----
def _score(r):
    # min residual first; tie-break flatter torso (max link pitch, then sum)
    return (r["pos_err_mm"], max(r["pitch_deg"]), sum(r["pitch_deg"]))

passers = [r for r in rows if r["env_ok"] and r["pos_err_mm"] < POS_THR_MM]
found = bool(passers)
if found:
    best = min(passers, key=_score)
    print(f"\nFOUND {len(passers)} passers; best residual {best['pos_err_mm']:.3f} mm"
          f" at cand dist {best['cdist']:.3f} m face {best['cface_deg']:.1f}deg "
          f"yaw_delta {best['yd_deg']:.1f}deg", flush=True)
    print("  world stance:", np.round(best["world"]["bx"], 4), np.round(best["world"]["by"], 4),
          np.round(best["world"]["byaw"], 4), "rad =", np.round(np.degrees(best["world"]["byaw"]), 2), "deg",
          "  pitch_deg:", np.round(best["pitch_deg"], 2), flush=True)
else:
    # Pareto: for each distance, best residual (and best residual among envelope-ok)
    print("\nNO passers. Building distance->residual/torso Pareto...", flush=True)
    for r in sorted(rows, key=lambda x: x["pos_err_mm"])[:10]:
        print(f"  min-residual: dist={r['cdist']:.3f}m pos={r['pos_err_mm']:.2f}mm "
              f"env_ok={r['env_ok']} pitch={np.round(r['pitch_deg'],1)} "
              f"world=({np.round(r['world']['bx'],3)},{np.round(r['world']['by'],3)},"
              f"{np.round(np.degrees(r['world']['byaw']),1)})", flush=True)

# nearest envelope-ok stance (closest to target that stays inside envelope)
env_oks = [r for r in rows if r["env_ok"]]
nearest_env = min(env_oks, key=lambda x: x["cdist"]) if env_oks else None

result = dict(
    case=CASE, window="F75-88", found=found,
    pitch_limit_deg=[float(v) for v in PITCH_LIM],
    pos_thr_mm=POS_THR_MM,
    n_cells=len(cells), n_yaws=int(round(2 * YAW_HALF / YAW_STEP)) + 1,
    n_solves=len(rows), n_env_ok=n_ok_env, n_pass=n_pass,
    elapsed_s=round(time.time() - t_start, 1),
    obj_center=[float(v) for v in obj_center],
    scan_spec=dict(r_min=R_MIN, r_max=R_MAX, xy_step=XY_STEP,
                   yaw_half_deg=YAW_HALF, yaw_step_deg=YAW_STEP,
                   n_local=N_LOCAL, n_rand=N_RAND, max_nfev=MAX_NFEV,
                   torso_pitch_hard=True, torso_pitch_relax=False),
    best=(dict(cdist=best["cdist"], cface_deg=best["cface_deg"], yd_deg=best["yd_deg"],
               pos_err_mm=best["pos_err_mm"], ori_err_deg=best["ori_err_deg"],
               pitch_deg=best["pitch_deg"],
               world=[float(best["world"]["bx"]), float(best["world"]["by"]),
                      float(best["world"]["byaw"])])
          if found else None),
    nearest_env_ok=(dict(cdist=nearest_env["cdist"], pos_err_mm=nearest_env["pos_err_mm"],
                         pitch_deg=nearest_env["pitch_deg"],
                         world=[float(nearest_env["world"]["bx"]), float(nearest_env["world"]["by"]),
                                float(nearest_env["world"]["byaw"])])
                    if nearest_env else None),
)
out_json = os.path.join(OUT_DIR, "scan_result.json")
with open(out_json, "w") as f:
    json.dump(result, f, indent=1)
print(f"\nwrote {out_json}; found={found} n_solves={len(rows)} "
      f"env_ok={n_ok_env} pass={n_pass}", flush=True)
