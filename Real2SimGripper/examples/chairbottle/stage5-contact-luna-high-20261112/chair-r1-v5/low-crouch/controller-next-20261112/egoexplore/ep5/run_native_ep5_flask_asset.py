import os, sys, json, pickle, gc
from pathlib import Path
import numpy as np
import torch
ROOT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5")
BASE=ROOT/"ras-mainv3-20261112"
SCENE=BASE/"scene"
OUT=ROOT/"actual-flask-sam3d-20261112"
REPO=BASE/"ras_repo"
def main():
    sys.path.insert(0,str(REPO))
    os.chdir(REPO)
    from src.instance_generation import generate_3d_asset_in_subprocess
    with open(SCENE/"_pre_dedup_masks.pkl","rb") as f: cache=pickle.load(f)
    colors=cache["images_dict"]
    world_points=np.asarray(cache["world_points"])
    extrinsics=np.stack([np.loadtxt(p) for p in sorted((SCENE/"extrinsics").glob("*.txt"),key=lambda p:int(p.stem))])
    z=np.load(OUT/"sam3_candidates.npz")
    mask=np.asarray(z["f509_positive_negative"][0],dtype=np.uint8)
    if mask.ndim==3: mask=mask[0]
    if mask.sum()<500: raise RuntimeError(f"selected mask too small: {mask.sum()}")
    fid=74
    np.savez_compressed(OUT/"selected_flask_mask.npz",source_frame=np.array([509]),ras_frame=np.array([fid]),mask=mask)
    print(f"native SAM3D source=F509 ras={fid} pixels={int(mask.sum())}",flush=True)
    instances=generate_3d_asset_in_subprocess(
      {"actual glass flask":[[{"frame_id":fid,"mask":mask}]]},
      {"actual glass flask":[fid]},
      np.stack([colors[i] for i in range(len(colors))]),world_points,extrinsics,
      config_file="./models/SAM3D/checkpoints/pipeline.yaml",compile_model=False)
    obj=instances["actual glass flask"][0]
    mesh=obj["original_mesh"]
    T=np.asarray(obj["T"])
    mesh.export(OUT/"flask_F509_sam3d_local.glb")
    np.save(OUT/"flask_F509_sam3d_T_ras.npy",T)
    mesh_world=mesh.copy()
    mesh_world.apply_transform(T)
    mesh_world.export(OUT/"flask_F509_sam3d_world.glb")
    audit=json.loads((OUT/"mask_candidate_audit.json").read_text())
    audit["sam3d_asset"]={"source_frame":509,"ras_frame":fid,"mask_area_px":int(mask.sum()),"mesh_vertices":len(mesh.vertices),"mesh_faces":len(mesh.faces),"T_ras":T.tolist(),"status":"native RAS Stage3 SAM3D using same-episode annotated flask mask"}
    (OUT/"mask_candidate_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print("asset complete",audit["sam3d_asset"],flush=True)
if __name__=="__main__":
    main()

