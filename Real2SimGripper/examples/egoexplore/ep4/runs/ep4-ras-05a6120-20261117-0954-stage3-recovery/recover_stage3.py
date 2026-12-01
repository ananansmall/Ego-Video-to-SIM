#!/usr/bin/env python3
import argparse, json, os, pickle, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

REPO = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/ras-ep4-run/ReplicateAnyScene")
RUN = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954")
OUT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954-stage3-recovery/ras")
CACHE = OUT / "recovery_cache"
SRC = RUN / "ras"
META = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-vggt-confidence-20261117/vggt_stage2_metadata.npz")
WALL_FLOOR = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-vggt-confidence-20261117/wall_floor_masks.pkl")
VIDEO = Path("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4")
VLM = Path("/cto_studio/linzhengan/3d_ws/models/Qwen3.8-27B")
DEVICES = (3, 4)
INST_DIR = CACHE / "instances"

def atomic_pickle(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(value, f, protocol=5); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def load_pre():
    with open(SRC / "_pre_dedup_masks.pkl", "rb") as f: return pickle.load(f)

def load_dedup():
    d = pickle.load(open(CACHE / "deduplicated_masks.pkl", "rb"))
    return d.get("deduplicated_all_masks", d.get("deduplicated_masks", d))

def load_optimal():
    d = json.load(open(CACHE / "all_optimal_frame_ids.json", encoding="utf-8"))
    d = d.get("all_optimal_frame_ids", d)
    return {str(c): [int(x) for x in xs] for c, xs in d.items()}

def optimal_from_files():
    out = {}
    pat = re.compile(r"^(.*)_inst(\d+)_frame(\d+)\.jpg$")
    for p in sorted((SRC / "optimal_frames").glob("*_inst*_frame*.jpg")):
        m = pat.match(p.name)
        if m:
            c, i, f = m.group(1), int(m.group(2)), int(m.group(3))
            out.setdefault(c, [])
            while len(out[c]) <= i: out[c].append(None)
            out[c][i] = f
    if not out or any(x is None for xs in out.values() for x in xs):
        raise RuntimeError("original optimal-frame filenames are incomplete")
    return out

def validate_cache():
    launch = json.load(open(RUN / "launch.json", encoding="utf-8"))
    st = VIDEO.stat()
    if st.st_size != launch["input_video_size_bytes"] or st.st_mtime_ns != launch["input_video_mtime_ns"]:
        raise RuntimeError("source video identity differs from original launch")
    required = [SRC/"_pre_dedup_masks.pkl", SRC/"optimal_frames/instance_visibility.json",
                SRC/"coordinate_alignment.json", SRC/"point_cloud.ply", SRC/"scene_file-003_stage1.json",
                CACHE/"world_points_conf.npy", CACHE/"deduplicated_masks.pkl",
                CACHE/"all_optimal_frame_ids.json", META, WALL_FLOOR]
    for p in required:
        if not p.exists(): raise FileNotFoundError(p)
    c = np.load(CACHE/"world_points_conf.npy", mmap_mode="r")
    if c.shape != (41, 368, 720) or not np.isfinite(c).all(): raise RuntimeError("invalid confidence cache")
    with np.load(META) as z:
        if z["extrinsics"].shape != (41, 4, 4) or z["depths"].shape != (41, 368, 720):
            raise RuntimeError("invalid regenerated VGGT metadata")
    return launch

def verify_masks(dedup, optimal):
    expected = json.load(open(SRC/"optimal_frames/instance_visibility.json", encoding="utf-8"))
    if set(dedup) != set(expected): raise RuntimeError("category mismatch vs original visibility manifest")
    total = 0
    for c, instances in dedup.items():
        if len(instances) != len(expected[c]) or len(optimal.get(c, [])) != len(instances):
            raise RuntimeError(f"{c}: instance count mismatch")
        for i, entries in enumerate(instances):
            frames = sorted(int(e["frame_id"]) for e in entries)
            if frames != sorted(int(x) for x in expected[c][str(i)]):
                raise RuntimeError(f"{c}_{i}: visibility list differs from original")
        total += len(instances)
    if optimal != optimal_from_files():
        raise RuntimeError("optimal frame IDs differ from original saved JPEG filenames")
    if total != 57: raise RuntimeError(f"expected 57 masks, got {total}")
    return total

def setup_output():
    OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    for name in ("color", "depth", "extrinsics"):
        dst, src = OUT/name, SRC/name
        if not os.path.lexists(dst): os.symlink(src, dst, target_is_directory=True)
    for name in ("_pre_dedup_masks.pkl", "point_cloud.ply", "intrinsic.txt"):
        dst, src = OUT/name, SRC/name
        if not os.path.lexists(dst): os.symlink(src, dst)
    for name in ("coordinate_alignment.json", "scene_file-003_stage1.json"):
        if not (OUT/name).exists(): shutil.copy2(SRC/name, OUT/name)
    if not (OUT/"optimal_frames").exists(): shutil.copytree(SRC/"optimal_frames", OUT/"optimal_frames")
    p = SRC/"pick_place_frames.json"
    if p.exists() and not (CACHE/"original_pick_place_frames.json").exists():
        shutil.copy2(p, CACHE/"original_pick_place_frames.json")

def smoke_child(path):
    atomic_pickle(path, {"ready": True, "values": np.arange(257, dtype=np.int32)})

def run_smoke():
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE/f"subprocess_smoke_{os.getpid()}.pkl"
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--smoke-child", str(target)],
                       cwd=str(REPO), timeout=60, check=False)
    if p.returncode or not target.exists(): raise RuntimeError(f"subprocess smoke failed: {p.returncode}")
    data = pickle.load(open(target, "rb"))
    if not data["ready"] or data["values"].tolist() != list(range(257)):
        raise RuntimeError("subprocess smoke payload mismatch")
    print(f"subprocess smoke passed: atomic pickle survived child exit ({target.stat().st_size} bytes)", flush=True)

def valid_asset(path):
    try:
        d = pickle.load(open(path, "rb"))
        return len(d["original_mesh"].vertices) > 0 and np.asarray(d["T"]).shape == (4,4) and np.isfinite(d["T"]).all()
    except Exception: return False

def write_state(wid, done, total, status):
    atomic_json(CACHE/f"worker{wid}_state.json", {"worker":wid,"completed":done,"total":total,
                "status":status,"updated_at":time.strftime("%Y-%m-%d %H:%M:%S")})

def worker_main(wid):
    os.chdir(REPO); sys.path.insert(0, str(REPO))
    from src.instance_generation import generate_3d_asset
    pre, dedup, optimal = load_pre(), load_dedup(), load_optimal()
    with np.load(META) as z: extrinsics = z["extrinsics"]
    colors = [pre["images_dict"][i] for i in range(41)]; points = pre["world_points"]
    jobs = [(c,i,m,int(optimal[c][i])) for c,xs in dedup.items() for i,m in enumerate(xs)]
    mine = jobs[wid::len(DEVICES)]
    INST_DIR.mkdir(parents=True, exist_ok=True)
    done = sum(valid_asset(INST_DIR/f"{c}_inst{i}.pkl") for c,i,_,_ in mine)
    write_state(wid,done,len(mine),"loading")
    import importlib.util
    inf_path = REPO/"sam-3d-objects/notebook/inference.py"
    spec = importlib.util.spec_from_file_location("sam3d_notebook_inference", inf_path)
    if not spec or not spec.loader: raise RuntimeError(f"cannot load {inf_path}")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    inference = module.Inference(config_file="./models/SAM3D/checkpoints/pipeline.yaml", compile=False)
    for c,i,masks,fid in mine:
        out = INST_DIR/f"{c}_inst{i}.pkl"
        if valid_asset(out): continue
        mask = next(e["mask"] for e in masks if int(e["frame_id"]) == fid)
        value = generate_3d_asset(colors[fid], mask, points[fid], extrinsics[fid], inference)
        atomic_pickle(out, value)
        if not valid_asset(out): raise RuntimeError(f"invalid result {out}")
        done += 1; write_state(wid,done,len(mine),"running")
        print(f"[worker {wid}] saved {c}_inst{i} ({done}/{len(mine)})", flush=True)
    write_state(wid,len(mine),len(mine),"complete")
    print(f"[worker {wid}] complete", flush=True)

def durable_generate(masks, frames, colors, points, extrinsics):
    dedup, expected_frames = load_dedup(), load_optimal()
    if {c:len(v) for c,v in dedup.items()} != {c:len(v) for c,v in masks.items()} or frames != expected_frames:
        raise RuntimeError("run_stage3 inputs differ from validated masks/frame cache")
    env_src = json.load(open(RUN/"launch.json", encoding="utf-8"))["environment_overrides"]
    procs, logs = [], []
    for wid,gpu in enumerate(DEVICES):
        env = os.environ.copy(); env.update(env_src)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONPATH"] = str(REPO) + ":" + env.get("PYTHONPATH","")
        env["PYTHONUNBUFFERED"] = "1"
        log = open(CACHE/f"worker{wid}.log","ab",buffering=0); logs.append(log)
        p = subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"--worker",str(wid)],
            cwd=str(REPO),env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        procs.append(p)
        atomic_json(CACHE/f"worker{wid}_pid.json",{"pid":p.pid,"gpu":gpu,"worker":wid})
    last = None
    while any(p.poll() is None for p in procs):
        status=[]
        for wid,gpu in enumerate(DEVICES):
            try:
                s=json.load(open(CACHE/f"worker{wid}_state.json",encoding="utf-8"))
                status.append(f"GPU{gpu} {s['completed']}/{s['total']} {s['status']}")
            except Exception: status.append(f"GPU{gpu} starting")
        line="; ".join(status)
        if line != last: print("[recovery] "+line,flush=True); last=line
        time.sleep(5)
    codes=[p.wait() for p in procs]
    for f in logs: f.close()
    if any(c != 0 for c in codes): raise RuntimeError(f"worker exit codes: {codes}")
    result={}
    for c,instances in dedup.items():
        result[c]=[]
        for i in range(len(instances)):
            p=INST_DIR/f"{c}_inst{i}.pkl"
            if not valid_asset(p): raise RuntimeError(f"missing result {p}")
            result[c].append(pickle.load(open(p,"rb")))
    if sum(len(v) for v in result.values()) != 57: raise RuntimeError("expected 57 instance results")
    print("[recovery] restored all 57 assets in source order",flush=True)
    return result

def run_pipeline():
    launch=validate_cache()
    pre,dedup,optimal=load_pre(),load_dedup(),load_optimal()
    n=verify_masks(dedup,optimal); setup_output()
    atomic_json(CACHE/"recovery_identity.json",{
        "source_run":str(RUN),"source_git_head":launch["git_head"],"input_video":str(VIDEO),
        "input_video_size_bytes":VIDEO.stat().st_size,"input_video_mtime_ns":VIDEO.stat().st_mtime_ns,
        "vggt_metadata":str(META),"deduplicated_instance_count":n,
        "category_instance_counts":{c:len(v) for c,v in dedup.items()},
        "optimal_frame_ids":optimal,"recovery_method":"Stage 3 only; per-instance atomic pickle on GPUs 3/4"})
    print(f"[recovery] validated {n} exact masks and optimal frames; Stage 1/2 will be reused",flush=True)
    sys.path.insert(0,str(REPO)); os.chdir(REPO)
    import mainv3
    stage1_path=OUT/"scene_file-003_stage1.json"
    def cached_stage1(*args,**kwargs):
        return str(stage1_path),json.load(open(stage1_path,encoding="utf-8"))
    with np.load(META) as z:
        pred={"colors":[pre["images_dict"][i] for i in range(41)],
              "world_points":pre["world_points"],"world_points_conf":z["world_points_conf"].copy(),
              "extrinsics":z["extrinsics"].copy(),"intrinsic":z["intrinsic"].copy(),
              "depths":z["depths"].copy(),"point_cloud_data":None}
    wf=pickle.load(open(WALL_FLOOR,"rb"))
    def cached_stage2(*args,**kwargs): return pred,dedup,wf["wall_masks"],wf["floor_masks"]
    mainv3.run_stage1=cached_stage1
    mainv3.run_stage2=cached_stage2
    mainv3.generate_3d_asset_in_subprocess=durable_generate
    args=argparse.Namespace(input_video=str(VIDEO),output_path=str(OUT),vlm_checkpoint=str(VLM),
        max_frames=41,max_frames_stage1=12,vggt_model="vggt_omega",enable_stage4=False,
        enable_stage5=False,enable_stage6=False,enable_physics_validation=False,physics_sim_steps=300,
        stage4_iterations=8,stage4_temporal_radius=5,stage4_use_mast3r=False,stage5_method="scene_graph")
    mainv3.main(args)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true"); p.add_argument("--smoke-child")
    p.add_argument("--worker",type=int); p.add_argument("--run",action="store_true")
    a=p.parse_args()
    if a.smoke_child: smoke_child(a.smoke_child)
    elif a.worker is not None: worker_main(a.worker)
    elif a.smoke: run_smoke()
    elif a.run: run_pipeline()
    else: p.error("select --smoke, --worker ID, or --run")

if __name__=="__main__": main()

