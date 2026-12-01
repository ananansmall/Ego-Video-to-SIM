import hashlib,json,os,sys,time,pickle,multiprocessing
from pathlib import Path
import numpy as np

RAS=Path("/tmp/ras-file015.UBAoo8")
ATTEMPT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116")
ROOT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5")
CACHE=ATTEMPT/"stage2_resume_cache/dedup_masks.pkl"
OUT=ATTEMPT/"stage3_single_bottle_smoke"
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(RAS))
from cached_map import load_cached
from src.geometry_utils import align_vggt_predictions,get_optimal_view_frame_id
from src.instance_generation import generate_3d_asset_in_subprocess

def main():
 os.chdir(RAS)
 t0=time.time()
 pred=load_cached()
 alignment=json.load(open(ATTEMPT/"ras_gpu03_full/coordinate_alignment.json"))
 pred=align_vggt_predictions(pred,np.asarray(alignment["R"]),np.asarray(alignment["t"]))
 with CACHE.open("rb") as f: masks=pickle.load(f)
 if "bottle" not in masks or not masks["bottle"]: raise RuntimeError("Exact Stage2 cache has no bottle instance")
 instance=masks["bottle"][0]
 fid,dynamic,motion=get_optimal_view_frame_id(pred["world_points"],instance,world_points_conf=pred["world_points_conf"])
 expected=json.load(open(ATTEMPT/"ras_gpu03_full/optimal_frames/instance_visibility.json"))
 vis=expected["bottle"]["0"]
 if fid!=21 or fid not in vis: raise RuntimeError(f"Stage3 bottle_0 source selection mismatch: fid={fid}; expected original 21, visible={vis}")
 mask=next(np.asarray(d["mask"],dtype=bool) for d in instance if int(d["frame_id"])==fid)
 instance_count=sum(len(v) for v in masks.values())
 result={"stage2_cache":str(CACHE),"stage2_cache_sha256":hashlib.sha256(CACHE.read_bytes()).hexdigest(),"exact_cache_instance_count":int(instance_count),"category":"bottle","instance_index":0,"selected_map_row":int(fid),"source_video_frame_id":int(pred["source_frames"][fid]),"visible_frame_ids":vis,"mask_pixels":int(mask.sum()),"motion":motion,"dynamic":bool(dynamic),"cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),"ninja_path":os.popen("command -v ninja").read().strip(),"nvcc_path":os.popen("command -v nvcc").read().strip(),"started":time.strftime("%Y-%m-%d %H:%M:%S")}
 print("SMOKE_INPUT "+json.dumps(result),flush=True)
 all_results=generate_3d_asset_in_subprocess({"bottle":[instance]},{"bottle":[fid]},pred["colors"],pred["world_points"],pred["extrinsics"])
 asset=all_results["bottle"][0]
 mesh=asset["original_mesh"]
 mesh_path=OUT/"bottle_inst0_stage3_texture_smoke.glb"
 mesh.export(mesh_path)
 T=np.asarray(asset["T"],dtype=float)
 mesh_info={"type":type(mesh).__name__,"geometry_count":len(mesh.geometry) if hasattr(mesh,"geometry") else 1,"bounds":np.asarray(mesh.bounds).tolist(),"extents":np.asarray(mesh.extents).tolist()}
 result.update({"status":"PASS","elapsed_seconds":time.time()-t0,"texture_baked_mesh":str(mesh_path),"mesh_sha256":hashlib.sha256(mesh_path.read_bytes()).hexdigest(),"mesh_info":mesh_info,"T":T.tolist(),"worker_success":True})
 (OUT/"smoke_result.json").write_text(json.dumps(result,indent=2))
 print("SMOKE_PASS "+json.dumps(result),flush=True)

if __name__ == "__main__":
 multiprocessing.freeze_support()
 main()
