#!/usr/bin/env python
"""round13 global stance reachability search for case ep4 (same test as 456).

Validates the hypothesis: base proximity alone makes the grasp window reachable
inside the HARD torso envelope [12,16,18] deg.  Base x/y/yaw are FREE variables
scanned around the object (NOT anchored to source reference):
  - XY: annulus around grasp-window pad target, horizontal radius [0.30,1.20] m,
        0.05 m Cartesian step (same grid as 456);
  - yaw: +/-45 deg around "facing the target", 10 deg step.
Ep4's grasp window F595-620 is DYNAMIC (pad moves ~34/50/32 mm), so each stance
metric = MAX over all 26 rows of (pad residual) and per-joint MAX of |torso link
pitch|, each row solved with solve_wbc_track (base+torso+arm one bounded least
squares) near the stance (base_range small ~1.5 cm), hard envelope [12,16,18]
(torso_pitch=rad(limits), torso_pitch_relax=False).
  - found=true if any stance has max-over-rows residual < 20 mm AND every row's
    |torso link pitch| <= [12,16,18];
  - best = min residual (tie flatter torso);
  - else: distance->residual/torso Pareto + closest envelope-ok stance.

ep4's geometry.json has no ik_initial_arm_seed_rad: 2 seeds (zeros+upright torso
and joint mid-range), per row best-of-seed is recorded to avoid local-minima
false negatives.

Usage: python -I stance_search_ep4.py <case> <pair_dir> <out_dir> <nproc>
"""
import json
import os
import sys
import time
import numpy as np

# module-level globals set once per worker (multiprocessing fork)
_G = {}


def _wbuild():
    import sys as _sys
    if "/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts" not in _sys.path:
        _sys.path.insert(0, "/cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts")
    from cb_large_range_sim import _build_scene, bp, lrt, rg  # noqa
    scene, robot = _build_scene(planar_base=True)
    joints = robot.get_active_joints()
    ji = {j.get_name(): jj for jj, j in enumerate(joints)}
    arm = [ji[f"right_arm_joint{jj}"] for jj in range(1, 7)] + [ji[f"torso_joint{jj}"] for jj in range(1, 5)]
    limits = np.vstack((bp._limits("right"),
                        [joints[ji[f"torso_joint{jj}"]].get_limits()[0] for jj in range(1, 5)]))
    q = robot.get_qpos()
    q[[ji[f"left_arm_joint{jj}"] for jj in range(1, 7)]] = rg.R1_LEFT_START
    robot.set_qpos(q)
    PITCH_LIM = np.array([12., 16., 18.])
    q_neutral = np.r_[limits[:6].mean(1), np.zeros(4)]
    seeds = []
    s0 = q[arm[:10]].copy(); s0[6:9] = 0.0
    seeds.append(s0)
    s1 = 0.5 * (limits[:, 0] + limits[:, 1]); s1[6:9] = 0.0
    seeds.append(s1)
    for s in seeds:
        try:
            s[6:9] = lrt.torso_pitch_coordinates(s[6:9], limits[6:9, 0], limits[6:9, 1],
                                                 np.radians(PITCH_LIM))
        except Exception:
            pass
    _G.update(scene=scene, robot=robot, arm=arm, limits=limits, q_neutral=q_neutral,
              seeds=seeds, PITCH_LIM=PITCH_LIM, R1P=np.asarray(rg.R1_BASE_P))


def _solve_row(bx, by, byaw, p0, R0):
    scene = _G["scene"]; robot = _G["robot"]; arm = _G["arm"]; limits = _G["limits"]
    PITCH_LIM = _G["PITCH_LIM"]; R1P = _G["R1P"]; q_neutral = _G["q_neutral"]
    best = None
    for seed in _G["seeds"]:
        initial_seed = np.r_[0., 0., 0., seed]
        try:
            from cb_large_range_sim import bp, lrt
            sol = lrt.solve_wbc_track(
                robot, "right", arm, limits, np.full(1, bx-R1P[0]), np.full(1, by-R1P[1]),
                [(p0, R0)], p0[None], bp.se2_pose, bp._gripper_pad_fk,
                ref_yaw=np.full(1, byaw), n_local=1, n_rand=0, max_nfev=45,
                base_range=0.015, yaw_max=np.radians(2.0), base_step_max=.015,
                joint_step_max=10., w_pos=42., w_ori=4., w_base=3., w_yaw=.8,
                w_bcont=4., w_cont=1.5, w_limit=.5, w_posture=.15,
                q_neutral=q_neutral, initial_seed=initial_seed,
                torso_pitch=np.radians(PITCH_LIM), torso_pitch_relax=False,
                optimize_continuity=False)
        except Exception:
            continue
        bo, ao, pe, oe = sol
        pitch = np.abs(lrt.torso_link_pitch(ao[0, 6:9]))
        cand = (float(np.max(pe)), float(np.max(oe)),
                float(bo[0, 0]) + R1P[0], float(bo[0, 1]) + R1P[1], float(bo[0, 2]),
                np.array(pitch))
        if best is None or cand[0] < best[0]:
            best = cand
    # best = (pe, oe, wbx, wby, wbyaw, pitch array) or None
    return best


def _worker_stance(args):
    """One full stance: solve all 26 rows, aggregate per-stance metric."""
    bx, by, byaw, yaw_face, pts, Rs = args
    if "_built" not in _G:
        _wbuild()
        _G["_built"] = True
    res_rows = []
    for p0, R0 in zip(pts, Rs):
        r = _solve_row(bx, by, byaw, p0, R0)
        res_rows.append(r)
    # aggregate
    pes = [r[0] for r in res_rows if r is not None]
    oes = [r[1] for r in res_rows if r is not None]
    if not pes:
        return None
    pe_max = max(pes)
    oe_max = max(oes)
    # per-joint max over rows of |pitch|
    pitch_all = np.array([r[5] for r in res_rows if r is not None])   # [nrows,3]
    pitch_max = pitch_all.max(axis=0)
    pitch_deg = [float(v) for v in np.degrees(pitch_max)]
    env_ok = bool(np.all(pitch_max <= _G["PITCH_LIM"] + 1e-9))
    # resolved base of the worst row (the binding one)
    wk = int(np.argmax(pes))
    wb = res_rows[wk]
    return dict(cdist=float(np.hypot(bx - _C["ox"], by - _C["oy"])),
                cface_deg=float(np.degrees(yaw_face)),
                yd_deg=float(np.degrees(byaw - yaw_face)),
                world=dict(bx=wb[2], by=wb[3], byaw=wb[4]),
                pos_err_mm=pe_max, ori_err_deg=oe_max,
                pitch_deg=pitch_deg, env_ok=env_ok)


# module-global config set in main before pool start (read by workers on fork)
_C = {"ox": 0.0, "oy": 0.0, "PITCH_LIM": np.array([12.0, 16.0, 18.0])}


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("fork")
    CASE = sys.argv[1] if len(sys.argv) > 1 else "ep4"
    PAIR_DIR = sys.argv[2] if len(sys.argv) > 2 else (
        "/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/"
        "five-case-review/round9/shared-stage2.AGM8D5/ep4/input/pair")
    OUT_DIR = sys.argv[3] if len(sys.argv) > 3 else (
        f"/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/"
        f"five-case-review/round13/{CASE}")
    NPROC = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    MAX_STANCES = int(os.environ.get("R13_MAX_STANCES", "0")) or None

    PITCH_LIM = np.array([12.0, 16.0, 18.0])
    POS_THR_MM = 20.0
    R_MIN, R_MAX, XY_STEP = 0.30, 1.20, 0.05
    YAW_HALF, YAW_STEP = 45.0, 10.0
    os.makedirs(OUT_DIR, exist_ok=True)

    t = np.load(os.path.join(PAIR_DIR, "paired_targets.npz"), allow_pickle=False)
    frames = np.asarray(t["src_frames"], int)
    pad = np.asarray(t["T_world_pad"], float)
    obj = np.asarray(t["T_world_object"], float)
    i0 = int(np.searchsorted(frames, 595)); i1 = int(np.searchsorted(frames, 620))
    R_I = list(range(i0, i1 + 1))
    pts = [pad[i, :3, 3] for i in R_I]
    Rs = [pad[i, :3, :3] for i in R_I]
    tgt_p = pad[R_I][:, :3, 3].mean(0)
    obj_center = obj[R_I][:, :3, 3].mean(0)
    _C["ox"] = float(tgt_p[0]); _C["oy"] = float(tgt_p[1])
    ox_ = tgt_p[0]; oy_ = tgt_p[1]
    print(f"case={CASE} window F595-620 rows={len(R_I)} (dynamic) "
          f"pad_target_mean={np.round(tgt_p,4)} obj_center={np.round(obj_center,4)}",
          flush=True)

    rng_grid = np.arange(-R_MAX, R_MAX + XY_STEP / 2, XY_STEP)
    cells = [(bx, by) for bx in rng_grid for by in rng_grid
             if R_MIN - 1e-9 <= np.hypot(bx - ox_, by - oy_) <= R_MAX + 1e-9]
    n_yaws = int(round(2 * YAW_HALF / YAW_STEP)) + 1
    full_solves = len(cells) * n_yaws * len(R_I)
    print(f"XY cells {len(cells)}; yaws {n_yaws}; rows {len(R_I)}; "
          f"full solves ~{full_solves}", flush=True)

    stances = []
    for bx, by in cells:
        dx, dy = ox_ - bx, oy_ - by
        yaw_face = float(np.arctan2(dy, dx) - np.pi / 2.0)
        for yd in np.deg2rad(np.arange(-YAW_HALF, YAW_HALF + 1e-9, YAW_STEP)):
            stances.append((bx, by, yaw_face + yd, yaw_face))
    N_STANCES = len(stances) if MAX_STANCES is None else min(MAX_STANCES, len(stances))
    print(f"total stances {len(stances)}; will evaluate {N_STANCES} with {NPROC} procs", flush=True)

    t_start = time.time()
    results = []
    with mp.Pool(NPROC) as pool:
        work = [(bx, by, byaw, yaw_face, pts, Rs) for (bx, by, byaw, yaw_face) in stances[:N_STANCES]]
        for k, res in enumerate(pool.imap(_worker_stance, work, chunksize=2)):
            results.append(res)
            if (k + 1) % 250 == 0 or (k + 1) == N_STANCES:
                print(f"{k+1}/{N_STANCES} stances elapsed={time.time()-t_start:.0f}s", flush=True)
    elapsed = time.time() - t_start
    print(f"scan done in {elapsed:.0f}s", flush=True)

    rows_out = [r for r in results if r is not None]
    n_env_ok = sum(int(r["env_ok"]) for r in rows_out)
    n_pass = sum(int(r["env_ok"] and r["pos_err_mm"] < POS_THR_MM) for r in rows_out)

    # progress log
    with open(LOG_ := os.path.join(OUT_DIR, "scan_progress.log"), "w") as lf:
        lf.write(f"{len(rows_out)}/{N_STANCES} stances elapsed={elapsed:.0f}s "
                 f"env_ok={n_env_ok} pass={n_pass}\n")

    np.savez(os.path.join(OUT_DIR, "scan_all.npz"),
             rows=np.asarray([
                 np.array([r["cdist"], r["pos_err_mm"], r["ori_err_deg"],
                           r["pitch_deg"][0], r["pitch_deg"][1], r["pitch_deg"][2],
                           int(r["env_ok"]), r["world"]["bx"], r["world"]["by"], r["world"]["byaw"]])
                 for r in rows_out]))

    def _score(r):
        return (r["pos_err_mm"], max(r["pitch_deg"]), sum(r["pitch_deg"]))

    passers = [r for r in rows_out if r["env_ok"] and r["pos_err_mm"] < POS_THR_MM]
    found = bool(passers)
    best = None
    if found:
        best = min(passers, key=_score)
        print(f"\nFOUND {len(passers)} passers; best residual {best['pos_err_mm']:.3f}mm "
              f"dist {best['cdist']:.3f} face {best['cface_deg']:.1f} yaw_delta {best['yd_deg']:.1f} "
              f"world=({best['world']['bx']:.3f},{best['world']['by']:.3f},"
              f"{np.degrees(best['world']['byaw']):.1f}) pitch={np.round(best['pitch_deg'],2)}",
              flush=True)
    else:
        print("\nNO passers. min-residual samples:", flush=True)
        for r in sorted(rows_out, key=lambda x: x["pos_err_mm"])[:10]:
            print(f"  dist={r['cdist']:.3f} pos={r['pos_err_mm']:.2f} env={r['env_ok']} "
                  f"pitch={np.round(r['pitch_deg'],1)} "
                  f"world=({r['world']['bx']:.3f},{r['world']['by']:.3f},{np.degrees(r['world']['byaw']):.1f})",
                  flush=True)
    env_oks = [r for r in rows_out if r["env_ok"]]
    nearest_env = min(env_oks, key=lambda x: x["cdist"]) if env_oks else None

    result = dict(
        case=CASE, window="F595-620", dynamic=True, rows_in_window=len(R_I),
        found=found, pitch_limit_deg=[float(v) for v in PITCH_LIM], pos_thr_mm=POS_THR_MM,
        n_stances=N_STANCES, n_eval=len(rows_out),
        n_yaws=n_yaws, n_cells=len(cells), n_env_ok=n_env_ok, n_pass=n_pass,
        elapsed_s=round(elapsed, 1), nproc=NPROC, obj_center=[float(v) for v in obj_center],
        scan_spec=dict(r_min=R_MIN, r_max=R_MAX, xy_step=XY_STEP,
                       yaw_half_deg=YAW_HALF, yaw_step_deg=YAW_STEP,
                       n_local=1, n_rand=0, max_nfev=45, seeds_per_row=2,
                       base_range_m=0.015, torso_pitch_hard=True, torso_pitch_relax=False),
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
    with open(os.path.join(OUT_DIR, "scan_result.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"\nwrote {OUT_DIR}/scan_result.json found={found} "
          f"n_eval={len(rows_out)} env_ok={n_env_ok} pass={n_pass}", flush=True)
