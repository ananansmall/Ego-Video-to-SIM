from pathlib import Path
import sys

root=Path(sys.argv[1])
p=root/'src/models.py'
src=p.read_text()
src=src.replace('from vggt.models.vggt import VGGT\n','')
src=src.replace('from transformers import AutoModelForImageTextToText, AutoProcessor\n','')
src=src.replace('def load_vggt_model():\n','def load_vggt_model():\n    from vggt.models.vggt import VGGT\n')
src=src.replace('./sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz', '/cto_studio/linzhengan/mano_ws/do-as-i-do/reconstruction/modules/sam3/assets/bpe_simple_vocab_16e6.txt.gz')
p.write_text(src)
p=root/'src/utils.py'
src=p.read_text()
src=src.replace('from vggt.utils.load_fn import load_and_preprocess_images\n','')
# Only the unused generic VGGT loader references this symbol.
p.write_text(src)
p=root/'mainv3.py'
src=p.read_text()
for module, name in [('vggt_predict','vggt_predict'), ('vggt_omega_predict','vggt_omega_predict'), ('vggt4d_predict','vggt4d_predict')]:
    src=src.replace(f'from src.{module} import {name}\n','')
start=src.index('    if vggt_model_type == "vggt":',src.index('def run_stage2('))
end=src.index('    # SAM3分割',start)
src=src[:start]+'''    from cached_map import load_cached
    vggt_prediction_results = load_cached()
    print("Reusing the frozen source frames and VGGT-Omega map.", flush=True)

'''+src[end:]
p.write_text(src)

# Stage3 cache recovery: ignore false furniture pick/place detections and keep
# geometry-only verification available when optional transformers is absent.
p=root/'mainv3.py'
s=p.read_text()
old="        _pp_interactions = list(pick_place_result.get('interactions', []))\n"
new=old+"        _pp_interactions = [i for i in _pp_interactions if not i.get('instance_name', '').startswith(('table_inst', 'chair_inst'))]\n"
if old not in s: raise RuntimeError('pick/place interaction patch point missing')
s=s.replace(old,new,1)
p.write_text(s)
p=root/'tools/asset_verifier.py'
s=p.read_text()
old="try:\n    from transformers import AutoModelForVision2Seq, AutoProcessor\nexcept ImportError:\n    from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq\n    from transformers import AutoProcessor\n"
if old not in s: raise RuntimeError('asset verifier import block missing')
s=s.replace(old, '# Optional VLM imports are avoided; no configured local verifier checkpoint.\n', 1)
p.write_text(s)
