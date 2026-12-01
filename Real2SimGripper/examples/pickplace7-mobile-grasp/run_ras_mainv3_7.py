from argparse import Namespace
from pathlib import Path
import hashlib
import json
import os
import sys
import trimesh
import mainv3 as ras

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    source=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
    categories={'red tablecloth':'supported by floor','blue plate':'supported by floor','pink rubber duck':'held by hand'}
    stage1=out/f'scene_{source.stem}_stage1.json'
    stage1.write_text(json.dumps({'source':str(source),'categories_and_relations':categories,'provenance':'manual semantic labels from the same video; native left hand; release complete by source frame 107'},indent=2)+'\n')
    ras.run_stage1=lambda *_a,**_k:(str(stage1),categories)
    ras.main(Namespace(input_video=str(source),output_path=str(out),max_frames=113,max_frames_stage1=12,
        vggt_model='vggt_omega',vlm_checkpoint=os.environ['RAS_VLM_DIR'],enable_stage4=False,
        enable_stage5=False,enable_stage6=False,enable_physics_validation=False,physics_sim_steps=300))
    glb=out/'final_scene.glb'; scene=trimesh.load(glb,force='scene',process=False); nodes=list(scene.graph.nodes_geometry)
    supports={'table':[n for n in nodes if n.startswith('red tablecloth_')], 'plate':[n for n in nodes if n.startswith('blue plate_')]}
    dynamic=[n for n in nodes if n.startswith('pink rubber duck_')]
    if not supports['table'] or not supports['plate'] or len(dynamic)!=1:
        raise ValueError(f'Expected red support, blue plate and one duck. Nodes={nodes}')
    with __import__('numpy').load(os.environ['RAS_FROZEN_MAP']) as f: frames=f['source_frames'].tolist()
    manifest={'source_video':str(source),'source_sha256':sha(source),'final_scene_sha256':sha(glb),'extrinsic_source_frames':frames,'support_nodes':supports,'dynamic_nodes':dynamic,'categories_and_relations':categories,'manual_semantic_labels':True,'mapping':'fresh ReplicateAnyScene VGGT-Omega map of same source, 30 sampled source frames'}
    (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__': main()
